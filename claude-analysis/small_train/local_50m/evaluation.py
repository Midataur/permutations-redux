"""Exact-permutation and teacher-forced scores for the 25-point task."""
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F

from experiment import START, batch_tokens, perms_of

N = 25
OFFSET = N * N


def load_original(archive):
    """Read the original test words and check their labels without unpacking the ZIP."""
    prefix = "handoff-bundle/data/torn_bigger/test_data"
    with ZipFile(archive) as z:
        with z.open(prefix + ".csv") as f:
            words = np.loadtxt(f, delimiter=",", dtype=np.int64)
        with z.open(prefix + "_perms.csv") as f:
            labels = np.loadtxt(f, delimiter=",", dtype=np.int64)
    if words.shape != (2000, N) or words.min() < 0 or words.max() >= OFFSET:
        raise ValueError("Expected 2,000 original words of 25 tokens in [0, 624]")
    if not np.array_equal(perms_of(words), labels):
        raise ValueError("Computed permutations disagree with the original test labels")
    return words


@torch.inference_mode()
def evaluate(model, words, device, batch_size=256):
    """Score raw logits and greedy force_valid exact matches in one pass per batch.

    The true prefix and greedy prefix coincide until the first error. At that
    point the whole word has already failed, so only *whole-word* decoding
    scores can use this shortcut. Slot accuracy always uses the true prefix.
    """
    n = len(words)
    if not n or batch_size < 1:
        raise ValueError("Evaluation requires nonempty words and a positive batch size")
    loss_sum = 0.0
    slots = raw = valid = 0
    positions = torch.arange(N).view(1, N, 1)
    was_training = model.training
    model.eval()
    try:
        for i in range(0, n, batch_size):
            x, y = batch_tokens(words[i:i + batch_size])
            # Each label occurs once. Its inverse permutation gives the slot
            # where it is used, so it becomes unavailable at all later slots.
            used = y.argsort(dim=1).unsqueeze(1) < positions
            y = y.to(device)
            logits = model(x.to(device)).float()
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum")
            correct = logits.argmax(-1) == y
            legal = logits[..., OFFSET:OFFSET + N].masked_fill(used.to(device), -torch.inf)
            constrained = legal.argmax(-1) == (y - OFFSET)
            loss_sum += loss.item()
            slots += int(correct.sum().item())
            raw += int(correct.all(dim=1).sum().item())
            valid += int(constrained.all(dim=1).sum().item())
    finally:
        model.train(was_training)
    return dict(n_words=n, loss=loss_sum / (n * N), slot_accuracy=slots / (n * N),
                word_accuracy=raw / n, word_errors=n - raw,
                valid_word_accuracy=valid / n, valid_word_errors=n - valid)


@torch.inference_mode()
def greedy_original(model, words, device, batch_size=256):
    """Generate all 25 answers from scratch, choosing only unused permutation values."""
    was_training = model.training
    model.eval()
    correct = 0
    values = torch.arange(N, device=device)
    try:
        for i in range(0, len(words), batch_size):
            w = words[i:i + batch_size]
            x = torch.zeros((len(w), 2 * N), dtype=torch.long, device=device)
            x[:, :N] = torch.from_numpy(w).to(device)
            x[:, N] = START
            used = torch.zeros((len(w), N), dtype=torch.bool, device=device)
            answers = []
            for k in range(N):
                scores = model(x)[:, k, OFFSET:OFFSET + N]
                answer = scores.masked_fill(used, -torch.inf).argmax(-1)
                answers.append(answer)
                used = used | (values == answer[:, None])
                if k + 1 < N:
                    x[:, N + k + 1] = OFFSET + answer
            predicted = torch.stack(answers, dim=1).cpu().numpy()
            correct += int((predicted == perms_of(w)).all(axis=1).sum())
    finally:
        model.train(was_training)
    return dict(free_running_accuracy=correct / len(words), free_running_errors=len(words) - correct)

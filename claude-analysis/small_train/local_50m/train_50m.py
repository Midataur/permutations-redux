"""Train the small S10 -> S25 model or continue the published 50M run."""
import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

from evaluation import evaluate, greedy_original, load_original
from experiment import Model, batch_tokens, sample_words, train_words

ROOT = Path(__file__).resolve().parent
MILLION = 1_000_000
DEFAULT = dict(
    words=50 * MILLION, milestones=[m * MILLION for m in (5, 10, 20, 30, 40, 50)],
    layers=5, heads=4, grow=20_000, mix_end=36_000, warmup=500,
    start_lr=1e-3, end_lr=1e-5, weight_decay=0.05, batch=64, big=256,
    switch_at=0.90, check_every=64_000, save_every=256_000,
    val_size=4000, monitor_size=2000, test_size=20_000,
    val_seed=61319, monitor_seed=61320, test_seed=61321,
)
# Run both batch sizes, the curriculum, cosine decay, save/load and final scoring.
SMOKE = dict(
    words=1792, milestones=[512, 1024, 1792], grow=2, mix_end=5, warmup=2,
    check_every=128, save_every=512, switch_at=0.0,
    val_size=32, monitor_size=32, test_size=64,
)


def learning_rate(cfg, state, size):
    if "continuation_lr" in cfg:
        return cfg["continuation_lr"]
    step = state["step"]
    if step < cfg["warmup"]:
        return cfg["start_lr"] * (step + 1) / cfg["warmup"]
    if step < cfg["mix_end"]:
        return cfg["start_lr"]
    start = state["decay_start"]
    progress = (state["words"] + size - start) / (cfg["words"] - start)
    return cfg["end_lr"] + (cfg["start_lr"] - cfg["end_lr"]) * (
        1 + math.cos(math.pi * progress)) / 2


def atomic_write(path, writer):
    """Replace only after the new file has been fully written on this volume."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, data):
    atomic_write(path, lambda p: p.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n"))


def write_curve(path, rows):
    def write(tmp):
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    if rows:
        atomic_write(path, write)


def save_checkpoint(folder, cfg, state, model, opt, rng):
    checkpoint = dict(config=cfg, state=state, model=model.state_dict(),
                      optimizer=opt.state_dict(), torch_rng=torch.get_rng_state(),
                      numpy_rng=json.dumps(rng.bit_generator.state))
    path = folder / "latest.pt"
    milestone = state["words"] in cfg["milestones"]
    if milestone:
        name = f"words_{state['words']:08d}.pt"
        atomic_write(folder / name, lambda p: torch.save(checkpoint, p))
        atomic_write(path, lambda p: shutil.copyfile(folder / name, p))
    else:
        atomic_write(path, lambda p: torch.save(checkpoint, p))
    write_curve(folder / "learning_curve.csv", state["curve"])


def restore(path, cfg, model, opt, rng):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["config"] != cfg:
        raise ValueError("Checkpoint settings differ. Use a new --output directory.")
    model.load_state_dict(ckpt["model"])
    opt.load_state_dict(ckpt["optimizer"])
    rng.bit_generator.state = json.loads(ckpt["numpy_rng"])
    torch.set_rng_state(ckpt["torch_rng"])
    return ckpt["state"]


def show_score(name, result):
    n = result["n_words"]
    print(f"{name}  |  exact {n - result['word_errors']:,}/{n:,} "
          f"({result['word_accuracy']:.4%})  |  force_valid "
          f"{n - result['valid_word_errors']:,}/{n:,} ({result['valid_word_accuracy']:.4%})")
    if "free_running_errors" in result:
        print(f"  Original test, decoded from scratch: "
              f"{n - result['free_running_errors']:,}/{n:,} ({result['free_running_accuracy']:.4%})")


def make_model(cfg, device):
    model = Model(cfg["width"], cfg["layers"], cfg["heads"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["start_lr"],
                            weight_decay=cfg["weight_decay"], foreach=False)
    return model, opt


def refresh_dashboard(folder):
    """Update the same HTML report without requiring a second terminal."""
    if folder.parent != (ROOT / "50m-runs").resolve():
        return
    try:
        subprocess.run(["/bin/bash", str(ROOT / "dashboard.sh"), "--once"],
                       check=True, timeout=10, stdout=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"Dashboard refresh failed ({exc}). Training can continue.")


def train(folder, cfg, device, original, smoke, parent_cfg=None):
    latest = folder / "latest.pt"
    result_path = folder / "results.json"
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    model, opt = make_model(cfg, device)
    params = sum(p.numel() for p in model.parameters())
    if cfg["width"] == 128 and params != 1_163_008:
        raise RuntimeError(f"Unexpected parameter count {params}")
    print(f"{params:,} parameters  |  {cfg['words']:,} words  |  device {device}")
    print(f"Outputs: {folder}")
    state = dict(step=0, words=0, batch=cfg["batch"], decay_start=None, curve=[])
    def report():
        if not smoke:
            refresh_dashboard(folder)

    if latest.exists():
        state = restore(latest, cfg, model, opt, rng)
        print(f"Resumed at step {state['step']:,}, word {state['words']:,}.")
        write_curve(folder / "learning_curve.csv", state["curve"])
        if state["words"] == cfg["words"] and result_path.exists():
            saved = json.loads(result_path.read_text())
            if original is not None and "original_S25" not in saved:
                print("Adding the original test to the completed run.")
                saved["original_S25"] = score_original(model, original, device)
                write_json(result_path, saved)
            report()
            for name, result in saved.items():
                show_score(name, result)
            return
    elif any(folder.glob("words_*.pt")) or result_path.exists():
        raise RuntimeError("Missing latest.pt in an existing run. Restore a milestone or use --output.")
    elif parent_cfg is not None:
        source = ROOT / "50m-runs" / cfg["parent_run"] / "words_50000000.pt"
        if not source.is_file():
            raise FileNotFoundError(f"Missing completed parent checkpoint: {source}")
        state = restore(source, parent_cfg, model, opt, rng)
        if (state["words"] != cfg["parent_words"] or state["batch"] != cfg["big"]
                or state["step"] < cfg["mix_end"] or not opt.state
                or state["curve"][-1]["words"] != cfg["parent_words"]):
            raise ValueError("Expected a completed 50M run with AdamW state and batch 256.")
        print(f"Continuing {cfg['parent_run']} from {state['words']:,} words, "
              f"step {state['step']:,}. Fixed learning rate {cfg['continuation_lr']:.1e}.")

    manifest = folder / "config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != cfg:
        raise RuntimeError("Existing config differs. Use --output with a new directory.")
    write_json(manifest, cfg)
    with (folder / "sessions.jsonl").open("a") as f:
        print(json.dumps(dict(date=time.strftime("%Y-%m-%d %H:%M:%S %z"), device=str(device),
                              python=platform.python_version(),
                              torch=str(torch.__version__), numpy=np.__version__,
                              threads=torch.get_num_threads(), parameters=params,
                              start_word=state["words"])), file=f)

    if parent_cfg is not None:
        write_curve(folder / "learning_curve.csv", state["curve"])
        report()

    validation = train_words(np.random.default_rng(cfg["val_seed"]), cfg["val_size"])
    monitor = np.random.default_rng(cfg["monitor_seed"]).integers(625, size=(cfg["monitor_size"], 25))
    stop = False

    def request_stop(signum, frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    start_time = last_print = time.monotonic()
    first_word = state["words"]
    start_step = state["step"]
    total = cfg["words"]
    first_milestone = next(w for w in cfg["milestones"] if w > cfg.get("parent_words", 0))
    print("Press Ctrl+C once to save and pause.")
    while state["words"] < total:
        before, step = state["words"], state["step"]
        next_goal = next(w for w in cfg["milestones"] if w > before)
        size = min(state["batch"], next_goal - before)
        if step == cfg["mix_end"]:
            state["decay_start"] = before
        lr = learning_rate(cfg, state, size)
        opt.param_groups[0]["lr"] = lr
        x, y = batch_tokens(sample_words(rng, size, step, cfg["grow"], cfg["mix_end"]))
        opt.zero_grad(set_to_none=True)
        logits = model(x.to(device))
        loss = F.cross_entropy(logits.flatten(0, 1), y.to(device).flatten())
        loss.backward()
        opt.step()
        state["words"] += size
        state["step"] += 1
        words = state["words"]
        milestone = words == next_goal
        interval = cfg["check_every"] if state["batch"] == cfg["batch"] else cfg["save_every"]
        check = milestone or before // interval < words // interval
        if check or step == start_step or stop or time.monotonic() - last_print >= 20:
            last_loss = loss.item()
            if not math.isfinite(last_loss):
                raise FloatingPointError("Non-finite training loss. Previous checkpoint retained.")
            last_print = time.monotonic()
            speed = (words - first_word) / max(last_print - start_time, 1e-6)
            print(f"{words:,}/{total:,} ({words / total:.2%})  |  step {step + 1:,}  |  "
                  f"batch {size}  |  loss {last_loss:.6g}  |  lr {lr:.3g}  |  "
                  f"{speed:,.0f} words/s  |  ETA {(total - words) / speed / 3600:.2f} h")
        if check:
            val = evaluate(model, validation, device)
            if not math.isfinite(val["loss"]):
                raise FloatingPointError("Non-finite validation loss. Previous checkpoint retained.")
            print(f"  S10 validation  |  slots {val['slot_accuracy']:.3%}  |  "
                  f"words {val['word_accuracy']:.3%}  |  loss {val['loss']:.6g}")
            if state["batch"] == cfg["batch"] and val["slot_accuracy"] >= cfg["switch_at"]:
                state["batch"] = cfg["big"]
                print(f"  Increasing batch size to {state['batch']}.")
            # No S25 score participates in optimisation, scheduling, or selection.
            observed = evaluate(model, monitor, device) if milestone else {}
            if observed:
                show_score("  S25 monitor", observed)
            state["curve"].append(dict(
                words=words, step=step + 1, batch=size, lr=lr, batch_loss=last_loss,
                val_loss=val["loss"], val_slots=val["slot_accuracy"], val_words=val["word_accuracy"],
                s25_words=observed.get("word_accuracy"), s25_valid_words=observed.get("valid_word_accuracy"),
                s25_slots=observed.get("slot_accuracy")))
        if check or stop:
            save_checkpoint(folder, cfg, state, model, opt, rng)
            report()
            if milestone:
                print(f"  Saved words_{words:08d}.pt")
            if smoke and words == first_milestone:
                expected = rng.bit_generator.state
                old_model, old_opt = model, opt
                model, opt = make_model(cfg, device)
                rng = np.random.default_rng(999)
                state = restore(latest, cfg, model, opt, rng)
                if state["words"] != words or rng.bit_generator.state != expected:
                    raise RuntimeError("Smoke test failed to restore training position and data stream")
                for old, new in zip(old_model.parameters(), model.parameters()):
                    torch.testing.assert_close(old.cpu(), new.cpu(), rtol=0, atol=0)
                    for key in ("exp_avg", "exp_avg_sq", "step"):
                        torch.testing.assert_close(old_opt.state[old][key].cpu(),
                                                   opt.state[new][key].cpu(), rtol=0, atol=0)
                print("  Restored weights, AdamW state and random stream verified.")
            if stop:
                print(f"Paused at {words:,} words. Run the same command to resume.")
                return

    # Only the prescribed final checkpoint is scored on the available test sets.
    results = final_scores(model, cfg, device, original, smoke)
    write_json(result_path, results)
    report()
    for name, result in results.items():
        show_score(name, result)
    print("Smoke test passed. No research checkpoints changed." if smoke else
          f"Training complete. Final scores saved to {result_path}")


def final_scores(model, cfg, device, original, smoke=False):
    test = np.random.default_rng(cfg["test_seed"]).integers(625, size=(cfg["test_size"], 25))
    print("Scoring the final checkpoint on fresh S25 words.")
    results = {"fresh_S25": evaluate(model, test, device)}
    if original is not None:
        if smoke:
            original = original[:32]
        results["original_S25"] = score_original(model, original, device)
    return results


def score_original(model, original, device):
    print("Scoring the original test file, including full greedy decoding.")
    score = evaluate(model, original, device)
    score.update(greedy_original(model, original, device))
    if score["free_running_errors"] != score["valid_word_errors"]:
        print("Warning: greedy and masked exact-match counts differ. Check numerical ties.")
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continue-50m", action="store_true",
                        help="Extend a completed 50M run to 60M at fixed lr 1e-5 in a separate folder")
    parser.add_argument("--smoke", action="store_true", help="Short, isolated test of training and resumption")
    parser.add_argument("--evaluate", type=Path, metavar="CHECKPOINT",
                        help="Re-score a completed local_50m checkpoint without training or writing results")
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--threads", type=int, default=min(os.cpu_count() or 2, 8))
    parser.add_argument("--output", type=Path, help="Run directory under 50m-runs/ for live reporting.")
    parser.add_argument("--archive", type=Path, help="Optional handoff ZIP for the original 2,000-word test.")
    args = parser.parse_args()
    if args.evaluate and (args.smoke or args.continue_50m or args.output):
        parser.error("Run --evaluate separately from training, --output and --smoke.")
    if args.seed < 0 or args.seed in (DEFAULT["val_seed"], DEFAULT["monitor_seed"], DEFAULT["test_seed"]):
        parser.error("Choose a nonnegative training seed different from the evaluation seeds.")
    if args.width <= 0 or args.width % 4 or args.threads <= 0:
        parser.error("Use a positive width divisible by four and a positive thread count.")
    torch.set_num_threads(args.threads)
    has_mps = torch.backends.mps.is_available()
    if args.device == "mps" and not has_mps:
        parser.error("MPS unavailable. Check the selected Python environment or use --device cpu.")
    device = torch.device(("mps" if has_mps else "cpu") if args.device == "auto" else args.device)
    print(f"Python {platform.python_version()}  |  torch {torch.__version__}  |  "
          f"NumPy {np.__version__}  |  device {device}")
    archive = args.archive or ROOT / "handoff-bundle.zip"
    if args.archive and not archive.is_file():
        parser.error(f"Missing archive: {archive}")
    original = load_original(archive) if archive.is_file() else None
    if original is None:
        print("Fresh S25 test only. Supply --archive to also score the original file.")
    else:
        print("Verified the 2,000 original permutations in the handoff archive.")
    if args.evaluate:
        checkpoint = torch.load(args.evaluate, map_location="cpu", weights_only=True)
        cfg = checkpoint["config"]
        if checkpoint["state"]["words"] != cfg["words"]:
            parser.error("Use a completed checkpoint for final evaluation.")
        model = Model(cfg["width"], cfg["layers"], cfg["heads"]).to(device)
        model.load_state_dict(checkpoint["model"])
        for label, score in final_scores(model, cfg, device, original).items():
            show_score(label, score)
        return
    cfg = dict(DEFAULT, seed=args.seed, width=args.width)
    name = f"d{args.width}-seed{args.seed}"
    parent_cfg = None
    if args.continue_50m:
        parent_cfg = cfg
        extra = [512, 1024, 1792] if args.smoke else [m * MILLION for m in (2, 4, 6, 8, 10)]
        start = parent_cfg["words"]
        cfg = dict(parent_cfg, words=start + extra[-1], parent_run=name, parent_words=start,
                   continuation_lr=1e-5, milestones=parent_cfg["milestones"] + [start + m for m in extra])
        name += "-60m-lr1e-5"
        if args.output and args.output.resolve() == (ROOT / "50m-runs" / cfg["parent_run"]).resolve():
            parser.error("The continuation needs its own output folder.")
    if args.smoke:
        if parent_cfg is None:
            cfg.update(SMOKE)
        else:
            cfg.update(val_size=32, monitor_size=32, test_size=64, save_every=512)
        with tempfile.TemporaryDirectory(prefix=".smoke-50m-", dir=ROOT) as temp:
            train(Path(temp), cfg, device, original, True, parent_cfg)
        return
    published = (ROOT / "50m-runs" / "d128-seed42").resolve()
    if name == published.name:
        name += "-reproduction"
    folder = (args.output or ROOT / "50m-runs" / name).resolve()
    if folder == published:
        parser.error("Choose a new --output directory to preserve the published 50M result.")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Another process is already using {folder}.")
        train(folder, cfg, device, original, False, parent_cfg)


if __name__ == "__main__":
    main()

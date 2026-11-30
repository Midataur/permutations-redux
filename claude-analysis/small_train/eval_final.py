"""Final evaluation of a small model against torn-bigger-13's bar (section 3.29): word accuracy, teacher-forced, on 20,000 fresh
S_25 words and on the real 2,000-word test file, and free-running greedy decoding with force_valid (the repo's metric) on the
test file.  Usage: python eval_final.py --d 64 --layers 5 --heads 4 CKPT"""
import sys, json, numpy as np, torch
ck_path = sys.argv[-1]
sys.argv = [sys.argv[0], "evalfinal", "--minutes", "0"] + sys.argv[1:-1]
exec(open("train.py").read().split("log = dict(")[0])
ck = torch.load(ck_path); model.load_state_dict(ck["model"]); model.eval()


@torch.no_grad()
def tf(W):
    X, Y = batch_tokens(W); pr = torch.cat([model(X[i:i + 500]).argmax(-1) for i in range(0, len(W), 500)])
    ok = pr == Y; return float(ok.float().mean()), float(ok.all(1).float().mean()), int((~ok.all(1)).sum())


@torch.no_grad()
def free_running(W):
    """greedy decoding, each output restricted to the values not yet used (force_valid)"""
    B = len(W); x = torch.cat([torch.from_numpy(W), torch.full((B, 1), START)], 1); used = torch.zeros(B, N, dtype=torch.bool)
    out = []
    for k in range(N):
        lg = model(x)[:, k, NT:NT + N].masked_fill(used, float("-inf"))
        nxt = lg.argmax(-1); used[torch.arange(B), nxt] = True; out.append(nxt)
        x = torch.cat([x, (nxt + NT)[:, None]], 1)
    return torch.stack(out, 1).numpy()


res = {}
res["fresh_20k"] = tf(np.random.default_rng(777).integers(0, NT, (20000, NL)))
TW = np.loadtxt("/home/claude/data_peek/test_data.csv", delimiter=",", dtype=np.int64)
TP = np.loadtxt("/home/claude/data_peek/test_data_perms.csv", delimiter=",", dtype=np.int64)
assert np.array_equal(perms_of(TW), TP)
res["test_file_teacher_forced"] = tf(TW)
fr = free_running(TW); res["test_file_free_running_words"] = float((fr == TP).all(1).mean())
res["steps"], res["words"] = ck["step"], ck["words"]
print(json.dumps(res, indent=1))
json.dump(res, open(ck_path.replace(".pt", "_final_eval.json"), "w"), indent=1)

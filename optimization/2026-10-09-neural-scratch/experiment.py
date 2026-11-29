"""Random-initialized neural reconstruction and local-geometry controls.

The geometry arms replace the correction projector by a decoder tangent space.
They retain z, support, anchors, scaling, original alpha(h), gate and routing.
The reconstruction probes instead replace the additive direction only.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cass.dictionary import build_multilayer_dictionary, rank_by_energy
from cass.pipeline import code_for, ops_for, z_list_from_Z
from cass.tasks import ALL_TASKS, TASK_REGISTRY, synthetic_tasks, load_task, zs_prompt, icl_prompt
from cass.evaluate import exact_match

LAYERS = [12, 16]
MODEL = "llama31-8b"
ART = HERE / "artifacts"
PREP = ART / "prepared.pt"
KINDS = ["linear", "nonlinear"]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def atomic_save(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def pick_rows(x, indices):
    return torch.stack([a[i] for a, i in zip(x, indices)])


def deshare(x, u):
    return x - (x @ u) @ u.T


def svd_bases(x, ranks=None):
    """CPU float64 decompositions, same uncentered convention as CASS."""
    start = time.perf_counter()
    bases, inferred = [], []
    for i, a in enumerate(x):
        _, s, vh = np.linalg.svd(a.double().numpy(), full_matrices=False)
        r = int(ranks[i]) if ranks is not None else rank_by_energy(s, .90, 16)
        b = np.zeros((x.shape[-1], 16), dtype=np.float32)
        b[:, :r] = vh[:r].T
        bases.append(torch.from_numpy(b))
        inferred.append(r)
    return torch.stack(bases), torch.tensor(inferred), time.perf_counter() - start


def prepare():
    ART.mkdir(parents=True, exist_ok=True)
    if PREP.exists():
        receipt = json.loads((HERE / "preparation.json").read_text())
        assert sha(PREP) == receipt["prepared_sha256"]
        expected_path = HERE / "expected_sources.json"
        if expected_path.exists():
            assert receipt["source_sha256"] == json.loads(expected_path.read_text())
        # Selected activation layers are already bound by the prepared tensor hash.
        # Verify the actual query data/signatures used at serving time as well.
        for rel, digest in receipt["source_sha256"].items():
            if "/activations/" not in rel:
                assert sha(ROOT/rel) == digest, rel
        print("Prepared data already present and verified.", flush=True)
        return
    source_hashes, raw = {}, {l: [] for l in LAYERS}
    for name in ALL_TASKS:
        path = ROOT / f"results/{MODEL}/activations/{name}.pt"
        blob = torch.load(path, map_location="cpu", weights_only=False)
        g = blob["G"].float()
        assert g.shape[0] == 100 and torch.isfinite(g).all(), name
        for l in LAYERS:
            raw[l].append(g[:, l].clone())
        source_hashes[str(path.relative_to(ROOT))] = sha(path)
    rng = np.random.default_rng(271828)
    perms = np.stack([rng.permutation(100) for _ in ALL_TASKS])
    splits = {"train": torch.tensor(perms[:, :70]),
              "validation": torch.tensor(perms[:, 70:85]),
              "test": torch.tensor(perms[:, 85:])}
    data = {"tasks": ALL_TASKS, "layers": {}, "splits": splits}
    timing = {}
    for l in LAYERS:
        g = torch.stack(raw[l])
        gt = pick_rows(g, splits["train"])
        u_train = torch.from_numpy(np.linalg.svd(gt.double().mean(1).numpy().T,
                                                 full_matrices=False)[0][:, :1]).float()
        u_full = torch.from_numpy(np.linalg.svd(g.double().mean(1).numpy().T,
                                                full_matrices=False)[0][:, :1]).float()
        xt, xf = deshare(gt, u_train), deshare(g, u_full)
        # Rank is inferred from training rows only, then frozen for all arms/refits.
        bt, ranks, t_train = svd_bases(xt)
        bf, _, t_full = svd_bases(xf, ranks)
        data["layers"][l] = dict(raw=g, u_train=u_train, u_full=u_full,
                                  basis_train=bt, basis_full=bf, ranks=ranks,
                                  scale_train=xt.square().mean((1, 2), keepdim=True).sqrt(),
                                  scale_full=xf.square().mean((1, 2), keepdim=True).sqrt())
        timing[str(l)] = dict(train_svd_seconds=t_train, full_svd_seconds=t_full,
                              ranks=ranks.tolist())
    routes_path = ROOT / "rebuttal/2026-09-27/novel_fixed_route_per_task.csv"
    routes = {r["task"]: r["route"] for r in csv.DictReader(routes_path.open())}
    assert set(routes) == set(synthetic_tasks()) and len(routes) == 15
    data["routes"] = routes
    source_hashes[str(routes_path.relative_to(ROOT))] = sha(routes_path)
    # Require the same four-example signatures used in the original experiments.
    for name in synthetic_tasks():
        for seed in [0, 1, 2]:
            path = ROOT / f"results/{MODEL}/zcache/{name}_k4_s{seed}.pt"
            assert path.exists(), path
            source_hashes[str(path.relative_to(ROOT))] = sha(path)
    dataset_paths = ["third_party/function_vectors/dataset_files/"+v[0]
                     for v in TASK_REGISTRY.values()]
    dataset_paths += ["data/synthetic/_meta.json"] + [f"data/synthetic/{n}.json" for n in synthetic_tasks()]
    for relative in dataset_paths:
        source_hashes[relative] = sha(ROOT/relative)
    expected_path = HERE / "expected_sources.json"
    if expected_path.exists():
        expected = json.loads(expected_path.read_text())
        assert source_hashes == expected, [k for k in expected if source_hashes.get(k) != expected[k]]
    data["source_sha256"] = source_hashes
    atomic_save(PREP, data)
    write_json(HERE / "preparation.json", dict(
        prepared_sha256=sha(PREP), tasks=ALL_TASKS, novel_tasks=list(synthetic_tasks()),
        splits={k: v.tolist() for k, v in splits.items()}, timings=timing,
        source_sha256=source_hashes,
        scope="Row-disjoint activation reconstruction; Novel15 tasks excluded from fitting/selection."))
    print("Prepared 32 skills, two layers, 70/15/15 rows, frozen Novel15 routes.", flush=True)


class BatchedAE(nn.Module):
    def __init__(self, basis, ranks, nonlinear, seed, width=64, initialization="svd"):
        super().__init__()
        torch.manual_seed(seed)
        t, d, r = basis.shape
        assert width >= 2*r
        self.nonlinear = nonlinear
        self.w1 = nn.Parameter(torch.randn(t, d, width, device=basis.device) / d**.5)
        self.w2 = nn.Parameter(torch.zeros(t, width, r, device=basis.device))
        self.w3 = nn.Parameter(torch.randn(t, r, width, device=basis.device) / r**.5)
        self.w4 = nn.Parameter(torch.zeros(t, width, d, device=basis.device))
        mask = torch.arange(r, device=basis.device)[None, :] < ranks.to(basis.device)[:, None]
        self.register_buffer("mask", mask[:, None, :].float())
        # GELU(a)-GELU(-a)=a: both models start at exactly the SVD projector.
        # Unused hidden channels have random inputs, zero outputs, and can learn.
        with torch.no_grad():
            eye = torch.eye(r, device=basis.device).expand(t, r, r)
            c = 1. if nonlinear else .5
            self.w1[:, :, :r] = basis
            self.w1[:, :, r:2*r] = -basis
            self.w2[:, :r] = c*eye
            self.w2[:, r:2*r] = -c*eye
            self.w3[:, :, :r] = eye
            self.w3[:, :, r:2*r] = -eye
            self.w4[:, :r] = c*basis.transpose(1, 2)
            self.w4[:, r:2*r] = -c*basis.transpose(1, 2)
            if initialization == "random":
                for parameter in [self.w1, self.w2, self.w3, self.w4]:
                    for block in parameter:
                        nn.init.xavier_uniform_(block)
            else:
                assert initialization == "svd"

    def forward(self, x):
        h = x @ self.w1
        if self.nonlinear:
            h = F.gelu(h)
        z = (h @ self.w2) * self.mask
        h = z @ self.w3
        if self.nonlinear:
            h = F.gelu(h)
        return h @ self.w4


def nmse(pred, x):
    return (pred-x).square().sum((1, 2)) / x.square().sum((1, 2)).clamp_min(1e-12)


@torch.no_grad()
def metrics(pred, x):
    n = nmse(pred, x).cpu().tolist()
    c = F.cosine_similarity(pred, x, dim=-1).mean(1).cpu().tolist()
    return {"mean_nmse": float(np.mean(n)), "per_task_nmse": n,
            "mean_cosine": float(np.mean(c)), "per_task_cosine": c}


def state_cpu(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def synchronize(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def one_fit(model, train, val, lr, steps, every):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    with torch.no_grad():
        score = float(nmse(model(val), val).mean())
    best = dict(value=score, step=0, state=state_cpu(model))
    history = [{"step": 0, "validation_nmse": score}]
    for step in range(1, steps+1):
        opt.zero_grad(set_to_none=True)
        loss = nmse(model(train), train).mean()
        assert torch.isfinite(loss), "Non-finite training loss"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
        opt.step()
        if step % every == 0 or step == steps:
            with torch.no_grad():
                score = float(nmse(model(val), val).mean())
            history.append(dict(step=step, validation_nmse=score, training_nmse=float(loss.detach())))
            if score < best["value"]:
                best = dict(value=score, step=step, state=state_cpu(model))
    return best, history


def fit(args):
    data = torch.load(PREP, map_location="cpu", weights_only=True)
    device = args.device
    assert device == "cpu" or os.environ.get("CUDA_VISIBLE_DEVICES") in ["0", "1"]
    for seed in args.seeds:
        for l in LAYERS:
            stem = f"{args.kind}_l{l}_s{seed}"
            checkpoint, receipt = ART / f"{stem}.pt", HERE / f"{stem}.json"
            if receipt.exists() and checkpoint.exists():
                old = json.loads(receipt.read_text())
                assert old["prepared_sha256"] == sha(PREP)
                assert old["max_steps"] == args.steps and old["learning_rates"] == args.lrs
                print("RESUME completed", stem, flush=True)
                continue
            a = data["layers"][l]
            x = deshare(a["raw"], a["u_train"]) / a["scale_train"].clamp_min(1e-12)
            train, val, test = [pick_rows(x, data["splits"][k]).to(device)
                                for k in ["train", "validation", "test"]]
            basis, ranks = a["basis_train"].to(device), a["ranks"]
            candidates, selected = [], None
            seed_key = 10000 + seed*100 + l
            for lr in args.lrs:
                model = BatchedAE(basis, ranks, args.kind == "nonlinear", seed_key, initialization=args.initialization).to(device)
                synchronize(device)
                start = time.perf_counter()
                best, history = one_fit(model, train, val, lr, args.steps, args.every)
                synchronize(device)
                seconds = time.perf_counter()-start
                candidates.append(dict(lr=lr, best_step=best["step"],
                                       validation_nmse=best["value"], seconds=seconds, history=history))
                if selected is None or best["value"] < selected["value"]:
                    selected = {**best, "lr": lr}
                print(stem, "lr", lr, "selected_step", best["step"],
                      "val", best["value"], "seconds", round(seconds, 2), flush=True)
            model.load_state_dict(selected["state"])
            with torch.no_grad():
                heldout = metrics(model(test), test)
                svd = metrics((test @ basis) @ basis.transpose(1, 2), test)
            selected_state = state_cpu(model)
            # Refit only after validation selection, on all known-task rows.
            xf = (deshare(a["raw"], a["u_full"]) / a["scale_full"].clamp_min(1e-12)).to(device)
            final = BatchedAE(a["basis_full"].to(device), ranks,
                              args.kind == "nonlinear", seed_key, initialization=args.initialization).to(device)
            opt = torch.optim.Adam(final.parameters(), lr=selected["lr"])
            synchronize(device)
            start = time.perf_counter()
            for _ in range(selected["step"]):
                opt.zero_grad(set_to_none=True)
                loss = nmse(final(xf), xf).mean()
                assert torch.isfinite(loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(final.parameters(), 10.)
                opt.step()
            synchronize(device)
            refit_seconds = time.perf_counter()-start
            atomic_save(checkpoint, {"selected_train70_state": selected_state,
                                     "final_full100_state": state_cpu(final)})
            write_json(receipt, dict(kind=args.kind, layer=l, seed=seed,
                prepared_sha256=sha(PREP), checkpoint_sha256=sha(checkpoint),
                max_steps=args.steps, learning_rates=args.lrs, evaluation_interval=args.every,
                selected_lr=selected["lr"], selected_step=selected["step"],
                parameters_total=sum(p.numel() for p in final.parameters()),
                parameters_per_skill=sum(p.numel() for p in final.parameters())//len(ALL_TASKS),
                candidates=candidates, refit_seconds=refit_seconds,
                test70_model=heldout, svd_test70_model=svd,
                physical_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                gpu=torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu",
                torch=torch.__version__, initializer=args.initialization))
            print("FIT COMPLETE", stem, flush=True)


def controlled_ops(D, code, z, direction, device="cuda", alternate_bases=None):
    w = np.array([np.linalg.norm(code.coeffs[n]) for n in code.support])
    if not len(w):
        return ops_for(D, code, delta_vec=direction)
    w /= w.sum()
    target = sum(wi*np.linalg.norm(D.anchors[n]) for wi, n in zip(w, code.support))
    delta = direction * (target / max(np.linalg.norm(direction), 1e-12))
    mu = sum(wi*D.anchors[n] for wi, n in zip(w, code.support))
    gate = max(0., float(z @ mu / (np.linalg.norm(z)*np.linalg.norm(mu)+1e-12)))
    tensor = lambda v: torch.as_tensor(v, device=device, dtype=torch.float32)
    ops = []
    for l in D.layers:
        q = tensor(np.linalg.qr(np.concatenate([D.per_layer[l].bases[n]
                                                for n in code.support], axis=1))[0])
        altq = q if alternate_bases is None else tensor(orthogonal_span(
            np.concatenate([alternate_bases[l][n] for n in code.support], axis=1))[0])
        d, m = tensor(D.split(delta)[l]), tensor(D.split(mu)[l])
        def op(h, qq=q, aq=altq, dd=d, mm=m):
            h = h.float()
            diff = mm-h
            proj = (diff @ qq) @ qq.T
            alpha = (2.*(diff-proj).norm(dim=1)/(h.norm(dim=1)+1e-8)).clamp(max=1.)[:, None]
            return h + (gate*alpha+1.-gate)*dd + gate*alpha*((diff @ aq) @ aq.T)
        ops.append(op)
    return ops, list(D.layers)


def orthogonal_span(matrix):
    u, s, _ = np.linalg.svd(matrix, full_matrices=False)
    rank = int((s > max(float(s[0])*1e-6, 1e-12)).sum()) if len(s) else 0
    return u[:, :rank], s


def decoder_jacobian(net, latent):
    hidden = latent @ net.w3
    deriv = (.5*(1+torch.erf(hidden/2**.5)) + hidden*torch.exp(-hidden.square()/2)/(2*np.pi)**.5) if net.nonlinear else torch.ones_like(hidden)
    return (net.w3*deriv) @ net.w4


def evaluate(args):
    assert os.environ.get("CUDA_VISIBLE_DEVICES") in ["0", "1"]
    from cass.models import HookedLM
    data = torch.load(PREP, map_location="cpu", weights_only=True)
    G = {l: {n: data["layers"][l]["raw"][i].numpy() for i, n in enumerate(ALL_TASKS)} for l in LAYERS}
    D = build_multilayer_dictionary(G, r0=1)
    hlm = HookedLM(MODEL)
    for seed in args.seeds:
        outfile = HERE / f"evaluation_s{seed}.jsonl"
        done = {}
        if outfile.exists():
            for line in outfile.read_text().splitlines():
                row = json.loads(line)
                key = row["task"], row["method"]
                assert key not in done, key
                done[key] = row
        nets = {}
        for kind in KINDS:
            for l in LAYERS:
                a = data["layers"][l]
                state = torch.load(ART/f"{kind}_l{l}_s{seed}.pt", weights_only=True, map_location="cpu")
                net = BatchedAE(a["basis_full"], a["ranks"], kind=="nonlinear", seed)
                net.load_state_dict(state["final_full100_state"])
                nets[kind, l] = net.eval()
        with outfile.open("a") as f:
            for name in synthetic_tasks():
                task = load_task(name)
                path = ROOT/f"results/{MODEL}/zcache/{name}_k4_s{seed}.pt"
                assert sha(path) == data["source_sha256"][str(path.relative_to(ROOT))]
                Z = torch.load(path, weights_only=True, map_location="cpu").float()
                zl = z_list_from_Z(D, Z)
                z = np.mean(zl, axis=0)
                code = code_for(D, zl)
                w = np.array([np.linalg.norm(code.coeffs[n]) for n in code.support])
                if len(w):
                    w /= w.sum()
                alternative_geometry = {m: {} for m in ["svd_geometry", "linear_geometry", "nonlinear_geometry"]}
                geometry_diagnostics = {}
                recon = {method: {} for method in ["svd_probe", "linear_probe", "nonlinear_probe"]}
                for l in LAYERS:
                    a = data["layers"][l]
                    v = torch.from_numpy(D.split(z)[l]).float()[None, None, :].expand(len(ALL_TASKS), 1, -1)
                    scale = a["scale_full"].clamp_min(1e-12)
                    basis = a["basis_full"]
                    with torch.no_grad():
                        outputs = {"svd_probe": (v @ basis) @ basis.transpose(1, 2)}
                        outputs.update({k+"_probe": nets[k,l](v/scale)*scale for k in KINDS})
                    for kind in ["svd", *KINDS]:
                        if kind == "svd":
                            bases = basis.transpose(1,2)
                        else:
                            net = nets[kind,l]
                            with torch.no_grad():
                                enc = (v/scale) @ net.w1
                                if net.nonlinear: enc = F.gelu(enc)
                                latent = (enc @ net.w2) * net.mask
                                bases = decoder_jacobian(net, latent)
                        alternative_geometry[kind+"_geometry"][l] = {}
                        diagnostics = geometry_diagnostics.setdefault(kind+"_geometry", {}).setdefault(l, {})
                        for ti, n in enumerate(ALL_TASKS):
                            r = int(a["ranks"][ti])
                            uu, ss = orthogonal_span(bases[ti,:r].detach().numpy().T)
                            alternative_geometry[kind+"_geometry"][l][n] = uu
                            if n in code.support:
                                diagnostics[n] = dict(rank_budget=r, effective_rank=uu.shape[1], singular_values=ss.tolist())
                    for method, out in outputs.items():
                        recon[method][l] = sum((wi*out[ALL_TASKS.index(n), 0].numpy()
                                               for wi, n in zip(w, code.support)),
                                              np.zeros(D.d)) if len(w) else D.split(z)[l].copy()
                directions = {method: D.stack(v) for method, v in recon.items()}
                directions["cass_z_reference"] = z
                directions.update({m:z for m in alternative_geometry})
                # Numerical equivalence of the reference closure, before generation.
                original, _ = ops_for(D, code, delta_vec=z)
                reference, _ = controlled_ops(D, code, z, z)
                probe = torch.tensor(np.stack([D.split(z)[12], np.ones(D.d)]), device="cuda", dtype=torch.float32)
                for left, right in zip(original, reference):
                    torch.testing.assert_close(left(probe), right(probe), atol=3e-5, rtol=3e-5)
                methods = list(directions) + (["replace"] if data["routes"][name] == "replace" else [])
                for method in methods:
                    if (name, method) in done:
                        continue
                    if method == "replace":
                        rg = np.random.default_rng(100*seed+4)
                        ex = [task.fewshot_pool[i] for i in rg.choice(len(task.fewshot_pool), 4, replace=False)]
                        pp = [icl_prompt([e for i,e in enumerate(ex) if i!=j], x) for j,(x,_) in enumerate(ex)]
                        h = hlm.last_token_hiddens(pp, batch_size=4)
                        ops = []
                        for l in LAYERS:
                            vec = h[:, l].mean(0).to("cuda")
                            def op(h, v=vec):
                                return v.unsqueeze(0).expand_as(h).clone()
                            ops.append(op)
                    else:
                        ops, _ = controlled_ops(D, code, z, directions[method], alternate_bases=alternative_geometry.get(method))
                    synchronize("cuda")
                    start = time.perf_counter()
                    preds = hlm.generate([zs_prompt(x) for x,_ in task.eval_queries],
                                         max_new_tokens=8, batch_size=args.batch_size, op=ops, layer=LAYERS)
                    synchronize("cuda")
                    seconds = time.perf_counter()-start
                    ledger = [{"input": x, "target": y, "prediction": pred,
                               "correct": exact_match(pred,y,case_sensitive=True)}
                              for (x,y),pred in zip(task.eval_queries,preds)]
                    row = dict(task=name, seed=seed, method=method, support=code.support,
                               weights=w.tolist(), route=data["routes"][name],
                               query_count=len(ledger), predictions=ledger,
                               accuracy=float(np.mean([r["correct"] for r in ledger])),
                               seconds=seconds, physical_gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                               geometry_diagnostics=geometry_diagnostics.get(method),
                               prepared_sha256=sha(PREP))
                    f.write(json.dumps(row)+"\n")
                    f.flush()
                    print("EVAL", name, seed, method, row["accuracy"], flush=True)
        write_json(HERE/f"evaluation_s{seed}_done.json", {"complete": True, "sha256": sha(outfile)})


def summarize():
    rows = {}
    for seed in [0,1,2]:
        for line in (HERE/f"evaluation_s{seed}.jsonl").read_text().splitlines():
            r = json.loads(line)
            key = r["task"], r["seed"], r["method"]
            assert key not in rows
            assert len(r["predictions"]) == r["query_count"]
            recalc = np.mean([exact_match(p["prediction"],p["target"],True) for p in r["predictions"]])
            assert abs(recalc-r["accuracy"]) < 1e-12
            rows[key] = r
    methods = ["svd_probe", "linear_probe", "nonlinear_probe", "cass_z_reference", "svd_geometry", "linear_geometry", "nonlinear_geometry"]
    tasks = list(synthetic_tasks())
    summary = {"scope": __doc__, "task_count":len(tasks), "seeds":[0,1,2], "metrics":{}}
    for route in ["steering_only", "fixed_route"]:
        per_task = {}
        for method in methods:
            values=[]
            for name in tasks:
                rs = [rows[name,s,method] for s in [0,1,2]]
                for r in rs:
                    ref=rows[name,r["seed"],"svd_probe"]
                    assert r["support"]==ref["support"] and r["weights"]==ref["weights"] and r["route"]==ref["route"]
                    assert [(p['input'],p['target']) for p in r['predictions']]==[(p['input'],p['target']) for p in ref['predictions']]
                if route=="fixed_route" and rs[0]["route"]=="replace":
                    rs=[rows[name,s,"replace"] for s in [0,1,2]]
                values.append(float(np.mean([r["accuracy"] for r in rs])))
            per_task[method]=values
        result={m:{"mean":float(np.mean(v)),"per_task":dict(zip(tasks,v))} for m,v in per_task.items()}
        for m in methods[1:]:
            diff=np.array(per_task[m])-np.array(per_task["svd_probe"])
            rng=np.random.default_rng(90109)
            draws=diff[rng.integers(0,len(tasks),(20000,len(tasks)))].mean(1)
            result[m]["minus_svd"]={"mean":float(diff.mean()),"ci95":np.quantile(draws,[.025,.975]).tolist()}
        for m in ["linear_geometry", "nonlinear_geometry"]:
            diff=np.array(per_task[m])-np.array(per_task["svd_geometry"])
            rng=np.random.default_rng(90109)
            draws=diff[rng.integers(0,len(tasks),(20000,len(tasks)))].mean(1)
            result[m]["minus_svd_geometry"]={"mean":float(diff.mean()),"ci95":np.quantile(draws,[.025,.975]).tolist()}
        summary["metrics"][route]=result
    summary["fit_reports"]={}
    for kind in KINDS:
        recs=[json.loads((HERE/f"{kind}_l{l}_s{s}.json").read_text()) for s in [0,1,2] for l in LAYERS]
        summary["fit_reports"][kind]={"test_nmse":float(np.mean([r["test70_model"]["mean_nmse"] for r in recs])),
            "svd_test_nmse":float(np.mean([r["svd_test70_model"]["mean_nmse"] for r in recs])),
            "search_seconds_total":sum(sum(c["seconds"] for c in r["candidates"]) for r in recs),
            "refit_seconds_total":sum(r["refit_seconds"] for r in recs),
            "parameters_per_skill_per_layer":recs[0]["parameters_per_skill"],
            "selected_steps":[r["selected_step"] for r in recs], "initializers":[r["initializer"] for r in recs]}
    write_json(HERE/"summary.json",summary)
    print(json.dumps(summary["metrics"],indent=2),flush=True)


def selftest():
    torch.manual_seed(0)
    b=torch.linalg.qr(torch.randn(3,24,4)).Q
    ranks=torch.tensor([2,3,4])
    for i,r in enumerate(ranks): b[i,:,r:]=0
    x=torch.randn(3,8,24)
    target=(x@b)@b.transpose(1,2)
    parameter_counts=[]
    for kind in KINDS:
        net=BatchedAE(b,ranks,kind=="nonlinear",3,width=16)
        torch.testing.assert_close(net(x),target,atol=2e-6,rtol=2e-5)
        parameter_counts.append(sum(p.numel() for p in net.parameters()))
        best,hist=one_fit(net,x,x*.9,1e-3,5,1)
        assert np.isfinite(best["value"]) and len(hist)==6
        net.load_state_dict(best["state"])
    assert parameter_counts[0]==parameter_counts[1]
    # An actual nonlinear decoder must be able to depart from linear additivity.
    net=BatchedAE(b,ranks,True,3,width=16)
    with torch.no_grad(): net.w4[:,8:]+=torch.randn_like(net.w4[:,8:])*.05
    assert (net(x*2)-2*net(x)).abs().max()>.001
    random_net=BatchedAE(b,ranks,True,3,width=16,initialization='random')
    latent=torch.randn(3,1,4)*random_net.mask
    jac=decoder_jacobian(random_net,latent)
    eps=1e-3
    offset=torch.zeros_like(latent); offset[:,:,0]=eps
    decode=lambda v:F.gelu(v@random_net.w3)@random_net.w4
    numerical=(decode(latent+offset)-decode(latent-offset))/(2*eps)
    torch.testing.assert_close(jac[:,0:1],numerical,atol=1e-4,rtol=1e-3)
    assert (random_net(x)-target).abs().max()>.1
    assert orthogonal_span(np.zeros((24,4)))[0].shape == (24,0)
    # With fixed geometry/gate, changing direction must only change its additive term.
    from cass.solver import SparseCode
    rng=np.random.default_rng(21)
    D=build_multilayer_dictionary({l:{n:rng.normal(size=(8,24)) for n in ['a','b','c']}
                                  for l in LAYERS},r0=1,r_max=4)
    z=D.anchors['a'].copy()
    code=SparseCode({'a':np.ones(D.bases['a'].shape[1])},['a'],z,0.,0.)
    other=rng.normal(size=z.shape)
    aa,_=controlled_ops(D,code,z,z,device='cpu')
    bb,_=controlled_ops(D,code,z,other,device='cpu')
    h=torch.randn(5,24)
    norm=np.linalg.norm(z)
    for i,l in enumerate(LAYERS):
        q=torch.tensor(np.linalg.qr(D.per_layer[l].bases['a'])[0],dtype=torch.float32)
        mu=torch.tensor(D.split(z)[l],dtype=torch.float32)
        diff=mu-h
        alpha=(2.*(diff-(diff@q)@q.T).norm(dim=1)/(h.norm(dim=1)+1e-8)).clamp(max=1.)[:,None]
        # z == anchor makes the common gate 1, up to the denominator epsilon.
        dv=torch.tensor(D.split(z-other*norm/np.linalg.norm(other))[l],dtype=torch.float32)
        torch.testing.assert_close(aa[i](h)-bb[i](h),alpha*dv,atol=2e-6,rtol=2e-5)
    print("PASS: initializations, matched parameters, finite fits, nonlinear capacity, decoder Jacobian, rank cutoff, fixed gate.")


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["prepare","fit","evaluate","summarize","selftest"])
    p.add_argument("--kind",choices=KINDS)
    p.add_argument("--initialization",choices=["svd","random"],default="random")
    p.add_argument("--device",default="cuda")
    p.add_argument("--seeds",type=lambda x:[int(v) for v in x.split(',')],default=[0,1,2])
    p.add_argument("--steps",type=int,default=6000)
    p.add_argument("--every",type=int,default=50)
    p.add_argument("--lrs",type=lambda x:[float(v) for v in x.split(',')],default=[1e-4,3e-4,1e-3,3e-3])
    p.add_argument("--batch-size",type=int,default=25)
    args=p.parse_args()
    ART.mkdir(parents=True,exist_ok=True)
    if args.stage=="fit":
        assert args.kind
        fit(args)
    elif args.stage=="evaluate": evaluate(args)
    else: {"prepare":prepare,"summarize":summarize,"selftest":selftest}[args.stage]()


if __name__=="__main__":
    main()

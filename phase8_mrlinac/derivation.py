# -*- coding: utf-8 -*-
"""Phase 8 trainer derived from phase6_segresnet_opt/opt_train.py by a fixed list of text replacements (phase 6 unchanged).

  ft_train.py <- phase6_segresnet_opt/opt_train.py : option --init (start from a trained checkpoint, strict loading),
                 written to run_meta.json ; config label configs/phase8/<variant>.yaml.

Every replacement must match exactly once ; tests/test_ft_cpu.py checks that ft_train.py is exactly derive(phase-6 file).

    .venv\\Scripts\\python.exe phase8_mrlinac/derivation.py --write
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P6 = HERE.parent / "phase6_segresnet_opt"

TRAIN_PAIRS = [
    ('"""Phase 6 - optimised training of the 6-OAR SegResNet (same network, same folds, same evaluation).\n',
     '"""Phase 8 - adaptation of the converged SegResNet to MR-Linac images (fine-tuning on the DoseRAD2026 cases).\n'
     '\n'
     'Derived from phase6_segresnet_opt/opt_train.py by phase8_mrlinac/derivation.py. Only changes : option --init (the\n'
     'network starts from the weights of a trained checkpoint, loaded strictly, before the optimiser is built ; --resume\n'
     'still takes precedence), written to run_meta.json ("init_checkpoint") ; label of the config in run_meta.json :\n'
     'configs/phase8/<variant>.yaml.\n'
     '\n'
     'Docstring of phase 6 :\n'
     'Phase 6 - optimised training of the 6-OAR SegResNet (same network, same folds, same evaluation).\n'),
    ('    ap.add_argument("--config", default="configs/phase4/segresnet_6oar.yaml")\n',
     '    ap.add_argument("--config", default="configs/phase4/segresnet_6oar.yaml")\n'
     '    ap.add_argument("--init", default=None, help="checkpoint whose model_state initialises the network")\n'),
    ('    model = model.to(device)\n',
     '    if args.init:                                   # phase 8 : start from a trained network (strict loading)\n'
     '        _ck = torch.load(args.init, map_location="cpu", weights_only=False)\n'
     '        model.load_state_dict(_ck["model_state"], strict=True)\n'
     '        print(f"Poids initiaux : {args.init} (epoque {_ck.get(\'epoch\')}, val_dsc {_ck.get(\'val_dsc\')})", flush=True)\n'
     '        del _ck\n'
     '    model = model.to(device)\n'),
    ('"tag": args.tag, "model": "segresnet", "config": f"configs/phase6/{variant}.yaml",',
     '"tag": args.tag, "model": "segresnet", "config": f"configs/phase8/{variant}.yaml", "init_checkpoint": args.init,'),
]
FILES = {"ft_train.py": (P6 / "opt_train.py", TRAIN_PAIRS)}


def derive(src: str, pairs) -> str:
    for old, new in pairs:
        n = src.count(old)
        if n != 1:
            raise ValueError(f"{n} occurrence(s) au lieu de 1 : {old[:80]!r}")
        src = src.replace(old, new)
    return src


def expected(name: str) -> str:
    path, pairs = FILES[name]
    return derive(path.read_text(encoding="utf-8"), pairs)


if __name__ == "__main__":
    for name in FILES:
        text = expected(name)
        if "--write" in sys.argv:
            (HERE / name).write_text(text, encoding="utf-8", newline="\n")
            print(f"ecrit : {name} ({len(text)} caracteres)")
        else:
            same = (HERE / name).exists() and (HERE / name).read_text(encoding="utf-8") == text
            print(f"{name} : {'identique a la derivation' if same else 'DIFFERENT ou absent'}")

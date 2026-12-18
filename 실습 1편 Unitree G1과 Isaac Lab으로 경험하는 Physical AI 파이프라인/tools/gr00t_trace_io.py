"""Lossless, opt-in lecture evidence. No Isaac/torch dependency in the writer."""
import json
from pathlib import Path

import numpy as np


def numpy_copy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.array(value, copy=True)


class TraceWriter:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=False)
        self.counter = 0

    def snapshot(self, name, value):
        """Keep exact typed arrays separately; JSON describes the original tree."""
        target = self.root / name
        target.mkdir(exist_ok=False)
        index = 0

        def visit(item):
            nonlocal index
            if isinstance(item, dict):
                return {str(k): visit(v) for k, v in item.items()}
            if isinstance(item, (tuple, list)):
                return [visit(v) for v in item]
            if isinstance(item, np.ndarray) or hasattr(item, "detach"):
                array = numpy_copy(item)
                if array.dtype.hasobject:
                    raise TypeError("Object arrays cannot be stored safely")
                filename = f"array_{index:04d}.npy"
                index += 1
                np.save(target / filename, array, allow_pickle=False)
                return {"array_file": filename, "shape": list(array.shape), "dtype": str(array.dtype)}
            if isinstance(item, np.generic):
                return item.item()
            if item is None or isinstance(item, (str, bool, int, float)):
                return item
            raise TypeError(f"Unsupported trace value: {type(item).__name__}")

        tree = visit(value)
        (target / "index.json").write_text(json.dumps(tree, ensure_ascii=False, indent=2, allow_nan=False))
        return tree

    def event(self, payload):
        with (self.root / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")

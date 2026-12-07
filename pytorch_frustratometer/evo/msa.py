"""Reading and encoding multiple sequence alignments (FASTA via biotite, Stockholm)."""
import heapq
import os
from pathlib import Path

import torch
from biotite.sequence.io import fasta

GAP = ord("-")
MSA_SUFFIXES = (".fasta", ".fa", ".faa", ".aln", ".sto", ".stockholm")


def read_msa(path):
    """Return ``(ids, sequences)`` of an aligned FASTA or Stockholm file.

    ``id`` is the first word of the header; sequences are upper-cased with ``X`` and
    ``.`` turned into gaps.
    """
    path = Path(path)
    if path.suffix in (".sto", ".stockholm"):
        ids, seqs = _read_stockholm(path)
    else:
        try:
            entries = fasta.FastaFile.read(path, allow_duplicates=True)
        except TypeError:
            entries = fasta.FastaFile.read(path)
        with open(path) as handle:
            ids = [line[1:].split()[0] for line in handle if line.startswith(">")]
        seqs = [str(sequence) for sequence in entries.values()]
    seqs = [s.upper().replace("X", "-").replace(".", "-") for s in seqs]
    if len({len(s) for s in seqs}) != 1:
        raise ValueError("sequences in the alignment have different lengths")
    return ids, seqs


def _read_stockholm(path):
    rows: dict = {}
    with open(path) as handle:
        for line in handle:
            if line.startswith(("#", "//")) or not line.strip():
                continue
            name, sequence = line.split()
            rows[name] = rows.get(name, "") + sequence
    return list(rows), list(rows.values())


def encode(seqs) -> torch.Tensor:
    """Alignment as a ``[N, L]`` uint8 tensor of ASCII codes."""
    if len({len(s) for s in seqs}) != 1:
        raise ValueError("sequences in the alignment have different lengths")
    data = bytearray("".join(seqs).encode("ascii"))
    return torch.frombuffer(data, dtype=torch.uint8).view(len(seqs), -1)


def find_msas(paths):
    """Expand files, text-file lists, and directories into a sorted list of MSA files.

    Each path may be:
    * an MSA file (suffix in MSA_SUFFIXES) — used directly
    * a directory — searched recursively for MSA files
    * any other file — treated as a text file listing MSA paths, one per line
    """
    found = []
    for path in map(Path, paths):
        if path.is_dir():
            found += sorted(p for p in path.rglob("*") if p.is_file() and p.suffix in MSA_SUFFIXES)
        elif path.suffix not in MSA_SUFFIXES:
            for line in path.read_text().splitlines():
                line = line.strip()
                if line:
                    found.append(Path(line))
        else:
            found.append(path)
    return found


def partition(items, num_tasks):
    """Split ``[(name, path)]`` into ``num_tasks`` lists balanced by file size.

    Deterministic (largest first onto the least-loaded task), so every array task, and the
    stage that precomputes the shards, gets the same split from the same inputs.
    """
    heap = [(0, task) for task in range(num_tasks)]
    tasks = [[] for _ in range(num_tasks)]
    for name, path in sorted(items, key=lambda it: (-os.path.getsize(it[1]), it[0])):
        load, task = heapq.heappop(heap)
        tasks[task].append((name, path))
        heapq.heappush(heap, (load + os.path.getsize(path), task))
    return [sorted(t) for t in tasks]

# Records PyTorch autograd losses and gradients of the multicriteria layout criteria.
import gzip
import json

import torch

torch.set_default_dtype(torch.float64)
generator = torch.Generator().manual_seed(20261215)


def uniform(low, high, *shape):
    return low + (high - low) * torch.rand(*shape, generator=generator)


def integer(low, high):
    return int(torch.randint(low, high, (1,), generator=generator))


def stress(pos, terms):
    source = pos[[t["source"] for t in terms]]
    destination = pos[[t["destination"] for t in terms]]
    distance = torch.tensor([t["distance"] for t in terms])
    weight = torch.tensor([t["weight"] for t in terms])
    return (weight * ((source - destination).norm(dim=1) - distance) ** 2).mean()


def are_edge_pairs_crossed(p):
    # utils.are_edge_pairs_crossed of the authors' code, tiga1231/graph-drawing branch sgd.
    p1, p2, p3, p4 = p[:, :2], p[:, 2:4], p[:, 4:6], p[:, 6:]
    a = p2 - p1
    b = p3 - p4
    c = p1 - p3
    denom = a[:, 1] * b[:, 0] - a[:, 0] * b[:, 1]
    alpha = (b[:, 1] * c[:, 0] - b[:, 0] * c[:, 1]) / denom
    beta = (a[:, 0] * c[:, 1] - a[:, 1] * c[:, 0]) / denom
    return (0 < alpha) & (alpha < 1) & (0 < beta) & (beta < 1)


def crossings(pos, terms, lines):
    losses = []
    for term, line in zip(terms, lines):
        normal = torch.tensor(line["normal"])
        offset = line["offset"]
        nodes = term["first"] + term["second"]
        crossed = are_edge_pairs_crossed(pos[nodes].detach().view(1, 8))[0]
        side = torch.tensor([1.0, 1.0, -1.0, -1.0])
        prediction = pos[nodes] @ normal + offset
        loss = torch.relu(1 - side * prediction).sum()
        losses.append(term["weight"] * loss * crossed)
    return torch.stack(losses).mean()


def radial(pos, terms):
    point = pos[[t["node"] for t in terms]]
    center = torch.tensor([t["center"] for t in terms])
    aspect = torch.tensor([t["aspect"] for t in terms])
    radius = torch.tensor([t["radius"] for t in terms])
    weight = torch.tensor([t["weight"] for t in terms])
    offset = point - center
    distance = torch.stack([offset[:, 0] / aspect, offset[:, 1]], dim=1).norm(dim=1)
    return (weight * (distance - radius) ** 2).mean()


def overlaps(pos, sizes, terms):
    first = [t["first"] for t in terms]
    second = [t["second"] for t in terms]
    weight = torch.tensor([t["weight"] for t in terms])
    reach = (sizes[first] + sizes[second]) / 2 - (pos[first] - pos[second]).abs()
    reach = torch.relu(reach)
    return (weight * reach[:, 0] * reach[:, 1]).mean()


def case():
    count = integer(4, 11)
    positions = uniform(-3, 3, count, 2)
    sizes = uniform(0, 3, count, 2)
    stress_terms = [
        {"source": s, "destination": d, "distance": float(uniform(0.5, 4, 1)), "weight": float(uniform(0.1, 2, 1))}
        for s in range(count)
        for d in range(s + 1, count)
    ]
    crossing_terms, lines = [], []
    for _ in range(integer(1, 8)):
        nodes = torch.randperm(count, generator=generator)[:4].tolist()
        crossing_terms.append({"first": nodes[:2], "second": nodes[2:], "weight": float(uniform(0.1, 2, 1))})
        lines.append({"normal": uniform(-1, 1, 2).tolist(), "offset": float(uniform(-1, 1, 1))})
    radial_terms = [
        {
            "node": node,
            "center": uniform(-1, 1, 2).tolist(),
            "radius": float(uniform(0, 3, 1)),
            "aspect": float(uniform(0.5, 2, 1)),
            "weight": float(uniform(0.1, 2, 1)),
        }
        for node in range(count)
    ]
    overlap_terms = [
        {"first": s, "second": d, "weight": float(uniform(0.1, 2, 1))}
        for s in range(count)
        for d in range(s + 1, count)
    ]
    expected = {}
    for name, loss in [
        ("stress", lambda pos: stress(pos, stress_terms)),
        ("crossing", lambda pos: crossings(pos, crossing_terms, lines)),
        ("radial", lambda pos: radial(pos, radial_terms)),
        ("overlap", lambda pos: overlaps(pos, sizes, overlap_terms)),
    ]:
        pos = positions.clone().requires_grad_(True)
        value = loss(pos)
        value.backward()
        expected[name] = {"loss": value.item(), "gradient": pos.grad.tolist()}
    return {
        "positions": positions.tolist(),
        "sizes": sizes.tolist(),
        "stress": stress_terms,
        "crossings": crossing_terms,
        "lines": lines,
        "radial": radial_terms,
        "overlaps": overlap_terms,
        "expected": expected,
    }


fixture = {"torch_version": torch.__version__, "cases": [case() for _ in range(40)]}
with gzip.open("multicriteria_layout_torch.json.gz", "wt") as file:
    json.dump(fixture, file)

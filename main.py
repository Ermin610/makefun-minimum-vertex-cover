import os


def solve_mvc(n: int, adj: list[int]) -> int:
    """Exact minimum vertex cover via maximum independent set on complement graph (BBMC baseline)."""
    full = (1 << n) - 1
    degs = [(adj[i].bit_count(), i) for i in range(n)]
    degs.sort()
    order = [v for _, v in degs]
    pos = [0] * n
    for i, v in enumerate(order):
        pos[v] = i

    adj2 = [0] * n
    for i, v in enumerate(order):
        a = adj[v]
        m = 0
        while a:
            b = a & -a
            a ^= b
            m |= 1 << pos[b.bit_length() - 1]
        adj2[i] = m
    na2 = [full ^ adj2[i] ^ (1 << i) for i in range(n)]

    best = 0
    r = full
    while r:
        vb = r & -r
        best += 1
        r &= na2[vb.bit_length() - 1]

    def expand(cand: int, sz: int) -> None:
        nonlocal best
        rem = cand
        vs = []
        cs = []
        c = 0
        while rem:
            c += 1
            q = rem
            while q:
                vb = q & -q
                rem ^= vb
                v = vb.bit_length() - 1
                q &= adj2[v]
                vs.append(v)
                cs.append(c)
        for idx in range(len(vs) - 1, -1, -1):
            if sz + cs[idx] <= best:
                return
            v = vs[idx]
            nc = cand & na2[v]
            if not nc:
                if sz + 1 > best:
                    best = sz + 1
            else:
                expand(nc, sz + 1)
            cand ^= 1 << v

    expand(full, 0)
    return n - best


def main() -> None:
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    in_files = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not in_files:
        return
    in_name = in_files[0]
    in_path = os.path.join(in_dir, in_name)
    out_path = os.path.join(out_dir, in_name[:-3] + ".out")

    with open(in_path, "rb") as f:
        raw = f.read()

    it = map(int, raw.split())
    t = next(it)
    out_lines = []
    for _ in range(t):
        n = next(it)
        m = next(it)
        adj = [0] * n
        for _ in range(m):
            u = next(it)
            v = next(it)
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        out_lines.append(str(solve_mvc(n, adj)))

    with open(out_path, "wb") as f:
        f.write(("\n".join(out_lines) + "\n").encode("ascii"))


if __name__ == "__main__":
    main()

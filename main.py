import os
from itertools import islice

_BIT = [1 << i for i in range(41)]
_BIT_POS = {1 << i: i for i in range(41)}


def _bipartite_mis(comp: int, adj: list[int], bpos: dict[int, int] = _BIT_POS) -> int:
    # O(1) triangle quick-reject on the first three vertices of the component.
    t0 = comp
    for _ in range(3):
        if not t0:
            break
        vb = t0 & -t0
        t0 ^= vb
        au = adj[bpos[vb]] & comp
        if au:
            wb = au & -au
            if au & adj[bpos[wb]]:
                return -1

    # Bit-parallel 2-coloring BFS.
    vb = comp & -comp
    q0 = vb
    c0 = vb
    c1 = 0
    while q0:
        nxt = 0
        t = q0
        while t:
            b = t & -t
            t ^= b
            nxt |= adj[bpos[b]]
        nxt &= comp
        if nxt & c0:
            return -1
        q1 = nxt & ~c1
        c1 |= q1
        nxt2 = 0
        t = q1
        while t:
            b = t & -t
            t ^= b
            nxt2 |= adj[bpos[b]]
        nxt2 &= comp
        if nxt2 & c1:
            return -1
        q0 = nxt2 & ~c0
        c0 |= q0

    # Put the smaller bipartition side on the left for maximum matching (Konig's theorem).
    if c0.bit_count() > c1.bit_count():
        c0, c1 = c1, c0

    match_r = [-1] * 40
    free_r = c1
    matched = 0
    unmatched_l = []
    t = c0
    while t:
        b = t & -t
        t ^= b
        u = bpos[b]
        cand = adj[u] & free_r
        if cand:
            rb = cand & -cand
            free_r ^= rb
            match_r[bpos[rb]] = u
            matched += 1
        else:
            unmatched_l.append(u)

    if unmatched_l:
        def aug(x: int, vis_box: list[int]) -> bool:
            cand = adj[x] & c1 & ~vis_box[0]
            while cand:
                rb = cand & -cand
                cand ^= rb
                vis_box[0] |= rb
                r = bpos[rb]
                mr = match_r[r]
                if mr < 0 or aug(mr, vis_box):
                    match_r[r] = x
                    return True
            return False

        for u in unmatched_l:
            if aug(u, [0]):
                matched += 1

    return comp.bit_count() - matched


def solve_mvc(n: int, adj_in: list[int]) -> int:
    """Exact minimum vertex cover size via kernelization + zero-relabel bit-keyed BBMC."""
    bit = _BIT
    bpos = _BIT_POS

    nz = 0
    for a in adj_in:
        nz |= a
    if not nz:
        return 0

    mask = bit[n] - 1
    added = 0
    iso = mask ^ nz
    if iso:
        added += iso.bit_count()
        mask = nz

    cur_adj = adj_in
    adj_copy = None

    # Fast probe: skip peeling loop entirely if every active vertex already has degree >= 3.
    has_low = False
    t = mask
    while t:
        vb = t & -t
        t ^= vb
        nb = cur_adj[bpos[vb]] & mask
        nb1 = nb & (nb - 1)
        if not nb1 or not (nb1 & (nb1 - 1)):
            has_low = True
            break

    if has_low:
        while mask:
            peeled = False
            tmp = mask
            while tmp:
                vb = tmp & -tmp
                tmp ^= vb
                if not (mask & vb):
                    continue
                v = bpos[vb]
                nb = cur_adj[v] & mask
                if not nb:
                    added += 1
                    mask ^= vb
                    peeled = True
                elif not (nb & (nb - 1)):
                    # Degree-1 leaf: always optimal to include v in MIS and exclude its neighbor.
                    added += 1
                    mask &= ~(vb | nb)
                    peeled = True
                else:
                    nb2 = nb & (nb - 1)
                    if not (nb2 & (nb2 - 1)):
                        # Degree-2 vertex v with neighbors u1, u2.
                        b1 = nb & -nb
                        b2 = nb2
                        u1 = bpos[b1]
                        u2 = bpos[b2]
                        if cur_adj[u1] & b2:
                            # Triangle {v, u1, u2}: v dominates u1 and u2, so take v into MIS.
                            added += 1
                            mask &= ~(vb | nb)
                            peeled = True
                        else:
                            # Degree-2 folding: contract {v, u1, u2} into u2 with +1 MIS credit.
                            if adj_copy is None:
                                adj_copy = adj_in[:]
                                cur_adj = adj_copy
                            added += 1
                            mask &= ~(vb | b1)
                            add_to_u2 = (cur_adj[u1] & mask) & ~cur_adj[u2]
                            if add_to_u2:
                                cur_adj[u2] |= add_to_u2
                                t2 = add_to_u2
                                while t2:
                                    wb = t2 & -t2
                                    t2 ^= wb
                                    cur_adj[bpos[wb]] |= b2
                            peeled = True
            if not peeled:
                break

    if not mask:
        return n - added

    rem = mask
    while rem:
        vb = rem & -rem
        comp = vb
        fr = vb
        while fr:
            fb = fr & -fr
            fr ^= fb
            nxt = cur_adj[bpos[fb]] & rem & ~comp
            comp |= nxt
            fr |= nxt
        rem ^= comp

        k = comp.bit_count()
        if k <= 2:
            added += 1
            continue

        min_d = k
        max_d = 0
        deg_sum = 0
        adj_b: dict[int, int] = {}
        na_b: dict[int, int] = {}
        degs = []
        t = comp
        while t:
            b = t & -t
            t ^= b
            av = cur_adj[bpos[b]]
            d = (av & comp).bit_count()
            if d < min_d:
                min_d = d
            if d > max_d:
                max_d = d
            deg_sum += d
            adj_b[b] = av
            na_b[b] = comp & ~(av | b)
            degs.append((d, b))

        if min_d == k - 1:
            added += 1
            continue
        if max_d == 2:
            added += k >> 1
            continue
        if deg_sum <= (k * k) >> 1:
            bm = _bipartite_mis(comp, cur_adj, bpos)
            if bm >= 0:
                added += bm
                continue

        # Multi-start O(k) greedy lower bounds for immediate branch-and-bound pruning.
        best = 0
        r = comp
        while r:
            b = r & -r
            best += 1
            r &= na_b[b]

        b2 = 0
        r = comp
        while r:
            vb_hi = bit[r.bit_length() - 1]
            b2 += 1
            r &= na_b[vb_hi]
        if b2 > best:
            best = b2

        if min_d != max_d:
            degs.sort()
            b3 = 0
            r = comp
            for _, db in degs:
                if r & db:
                    b3 += 1
                    r &= na_b[db]
                    if not r:
                        break
            if b3 > best:
                best = b3
        else:
            r_hi = comp & ~(bit[n >> 1] - 1)
            if r_hi:
                b3 = 0
                r = comp
                while r_hi:
                    b = r_hi & -r_hi
                    b3 += 1
                    nb_hi = na_b[b]
                    r &= nb_hi
                    r_hi &= nb_hi
                while r:
                    b = r & -r
                    b3 += 1
                    r &= na_b[b]
                if b3 > best:
                    best = b3

        def expand(cand: int, sz: int, _na_b: dict[int, int] = na_b, _adj_b: dict[int, int] = adj_b) -> None:
            nonlocal best
            need = best - sz
            if need <= 0:
                if cand:
                    best = sz + 1
                    need = 1
                else:
                    return
            if need == 1:
                t_leaf = cand
                while t_leaf:
                    vb_l = t_leaf & -t_leaf
                    t_leaf ^= vb_l
                    nc = cand & _na_b[vb_l]
                    if nc:
                        if sz + 2 > best:
                            best = sz + 2
                        if nc & (nc - 1):
                            expand(nc, sz + 1)
                    cand ^= vb_l
                    if not (cand & (cand - 1)):
                        return
                return
            if cand.bit_count() <= need:
                return

            # Bit-parallel clique-cover coloring: skip first `need` classes without allocation.
            rem_c = cand
            c = need
            while rem_c and c:
                c -= 1
                vb_c = rem_c & -rem_c
                rem_c ^= vb_c
                q = rem_c & _adj_b[vb_c]
                while q:
                    wb = q & -q
                    rem_c ^= wb
                    q &= _adj_b[wb]
            if not rem_c:
                return

            # First overflow class (color = need + 1): zero-allocation fast path if rem_c empties.
            vb_c = rem_c & -rem_c
            rem_c ^= vb_c
            cm = vb_c
            q = rem_c & _adj_b[vb_c]
            while q:
                wb = q & -q
                rem_c ^= wb
                cm |= wb
                q &= _adj_b[wb]
            if not rem_c:
                cur_c = need + 1
                while cm:
                    if sz + cur_c <= best:
                        return
                    vb_b = cm & -cm
                    cm ^= vb_b
                    nc = cand & _na_b[vb_b]
                    if nc:
                        if nc & (nc - 1):
                            expand(nc, sz + 1)
                        elif sz + 2 > best:
                            best = sz + 2
                    elif sz + 1 > best:
                        best = sz + 1
                    cand ^= vb_b
                return

            classes = [cm]
            c_app = classes.append
            while rem_c:
                vb_c = rem_c & -rem_c
                rem_c ^= vb_c
                cm = vb_c
                q = rem_c & _adj_b[vb_c]
                while q:
                    wb = q & -q
                    rem_c ^= wb
                    cm |= wb
                    q &= _adj_b[wb]
                c_app(cm)

            cur_c = need + len(classes)
            for cm in reversed(classes):
                if sz + cur_c <= best:
                    return
                while cm:
                    vb_b = cm & -cm
                    cm ^= vb_b
                    nc = cand & _na_b[vb_b]
                    if nc:
                        if nc & (nc - 1):
                            expand(nc, sz + 1)
                        elif sz + 2 > best:
                            best = sz + 2
                    elif sz + 1 > best:
                        best = sz + 1
                    cand ^= vb_b
                    if sz + cur_c <= best:
                        return
                cur_c -= 1

        expand(comp, 0)
        added += best

    return n - added


def _solve_raw(raw: bytes) -> bytes:
    bit = _BIT
    out_lines: list[str] = []
    append = out_lines.append

    if len(raw) > 35000:
        pair_map = {
            f"{u} {v}".encode("ascii"): (u, v, bit[u], bit[v])
            for u in range(40)
            for v in range(40)
            if u != v
        }
        lines = raw.splitlines()
        t = int(lines[0])
        idx = 1
        for _ in range(t):
            nm = lines[idx].split()
            n = int(nm[0])
            m = int(nm[1])
            idx += 1
            end = idx + m
            if not m:
                append("0")
                idx = end
                continue
            adj = [0] * n
            for line in lines[idx:end]:
                try:
                    u, v, bu, bv = pair_map[line]
                    adj[u] |= bv
                    adj[v] |= bu
                except KeyError:
                    p = line.split()
                    u = int(p[0])
                    v = int(p[1])
                    adj[u] |= bit[v]
                    adj[v] |= bit[u]
            idx = end
            append(str(solve_mvc(n, adj)))
    else:
        it = map(int, raw.split())
        t = next(it)
        for _ in range(t):
            n = next(it)
            m = next(it)
            if not m:
                append("0")
                continue
            adj = [0] * n
            for u, v in islice(zip(it, it), m):
                adj[u] |= bit[v]
                adj[v] |= bit[u]
            append(str(solve_mvc(n, adj)))

    return ("\n".join(out_lines) + "\n").encode("ascii")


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

    result = _solve_raw(raw)
    with open(out_path, "wb") as f:
        f.write(result)


if __name__ == "__main__":
    main()

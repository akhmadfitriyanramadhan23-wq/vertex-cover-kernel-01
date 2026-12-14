import os

BITS = [1 << i for i in range(40)]


def mis_size(adj, mask):
    """Size of a maximum independent set inside mask (adj = neighbour bitmasks).

    A minimum vertex cover is the complement of a maximum independent set,
    so the answer for a graph is n - mis_size(...).
    """
    total = 0
    stack = [mask]
    while stack:
        mask = stack.pop()
        # Reduction: an isolated vertex is always taken; for a leaf, some
        # maximum independent set contains the leaf, so take the leaf and
        # drop its only neighbour. Repeat until neither exists.
        queue = []
        m = mask
        while m:
            bit = m & -m
            v = bit.bit_length() - 1
            if (adj[v] & mask).bit_count() <= 1:
                queue.append(v)
            m ^= bit
        head = 0
        while head < len(queue):
            v = queue[head]
            head += 1
            bit = BITS[v]
            if not mask & bit:
                continue
            nb = adj[v] & mask
            if not nb:
                total += 1
                mask ^= bit
            elif not nb & (nb - 1):
                total += 1
                mask &= ~(bit | nb)
                # Neighbours of the dropped neighbour may have become leaves.
                rest = adj[nb.bit_length() - 1] & mask
                while rest:
                    b = rest & -rest
                    queue.append(b.bit_length() - 1)
                    rest ^= b
        if not mask:
            continue
        # Split into connected components; solve each apart.
        first = mask & -mask
        comp = first
        frontier = first
        while frontier:
            nxt = 0
            f = frontier
            while f:
                bit = f & -f
                nxt |= adj[bit.bit_length() - 1]
                f ^= bit
            frontier = nxt & mask & ~comp
            comp |= frontier
        if comp != mask:
            stack.append(comp)
            stack.append(mask & ~comp)
            continue
        bip = bipartite_mis(adj, mask)
        if bip is not None:
            total += bip
        else:
            total += clique_in_complement(adj, mask)
    return total


def bipartite_mis(adj, mask):
    """MIS size if the (connected) component is bipartite, else None.

    By Koenig's theorem the minimum cover there is a maximum matching,
    found with Kuhn's augmenting-path search over bitmasks.
    """
    first = mask & -mask
    color0 = first
    color1 = 0
    seen = first
    frontier = first
    side = 0
    while frontier:
        nxt = 0
        f = frontier
        while f:
            bit = f & -f
            nxt |= adj[bit.bit_length() - 1]
            f ^= bit
        nxt &= mask & ~seen
        nn = nxt
        while nn:
            bit = nn & -nn
            if adj[bit.bit_length() - 1] & nxt:
                return None  # edge inside one side: odd cycle
            nn ^= bit
        if side:
            color0 |= nxt
        else:
            color1 |= nxt
        seen |= nxt
        frontier = nxt
        side ^= 1
    if color0.bit_count() > color1.bit_count():
        color0, color1 = color1, color0
    match_r = [-1] * 40
    matched_l = 0
    matching = 0
    m = color0
    while m:  # greedy matching first; augment only what is left
        bit = m & -m
        u = bit.bit_length() - 1
        m ^= bit
        nb = adj[u] & color1
        while nb:
            b = nb & -nb
            w = b.bit_length() - 1
            nb ^= b
            if match_r[w] < 0:
                match_r[w] = u
                matched_l |= bit
                matching += 1
                break

    def augment(u, seen_r):
        nb = adj[u] & color1 & ~seen_r[0]
        while nb:
            bit = nb & -nb
            w = bit.bit_length() - 1
            nb ^= bit
            seen_r[0] |= bit
            if match_r[w] < 0 or augment(match_r[w], seen_r):
                match_r[w] = u
                return True
        return False

    m = color0 & ~matched_l
    while m:
        bit = m & -m
        m ^= bit
        if augment(bit.bit_length() - 1, [0]):
            matching += 1
    return mask.bit_count() - matching


def clique_in_complement(adj, mask):
    """Maximum clique of the complement graph = maximum independent set here.

    Cheap bounds first (greedy independent sets below, a matching and, on
    dense graphs, a greedy clique cover above); if they meet, done. Otherwise
    vertices are relabelled by increasing degree and a bitset branch and
    bound (BBMC style) searches the complement with a greedy-colouring
    upper bound: a colour class there is a clique in the original graph.
    """
    verts = []
    m = mask
    while m:
        bit = m & -m
        verts.append(bit.bit_length() - 1)
        m ^= bit
    k = len(verts)
    deg = [0] * 40
    deg_sum = 0
    for v in verts:
        d = (adj[v] & mask).bit_count()
        deg[v] = d
        deg_sum += d
    verts.sort(key=deg.__getitem__)

    # Lower bound: greedy independent sets in degree order, both ways.
    best = 0
    for order in (verts, verts[::-1]):
        taken = 0
        blocked = 0
        for v in order:
            if not blocked >> v & 1:
                taken += 1
                blocked |= BITS[v] | adj[v]
        if taken > best:
            best = taken

    # Upper bound: alpha <= k - (size of any matching).
    matched = 0
    matching = 0
    for v in verts:
        if not matched >> v & 1:
            nb = adj[v] & mask & ~matched
            if nb:
                matched |= BITS[v] | (nb & -nb)
                matching += 1
    if best >= k - matching:
        return best

    # On dense graphs a greedy clique cover often meets the lower bound
    # (complete multipartite graphs, complements of sparse graphs).
    if deg_sum >= 0.35 * k * (k - 1):
        cover = 0
        rem = mask
        while rem:
            cover += 1
            bit = rem & -rem
            rem ^= bit
            cand = adj[bit.bit_length() - 1] & rem
            while cand:
                bit = cand & -cand
                rem ^= bit
                cand &= adj[bit.bit_length() - 1]
        if best >= cover:
            return best

    # Relabel by increasing degree; hadj[i] = non-neighbours of i here.
    pos = [0] * 40
    for i, v in enumerate(verts):
        pos[v] = i
    hadj = [0] * k
    full = (1 << k) - 1
    for i, v in enumerate(verts):
        nb = adj[v] & mask
        h = full ^ BITS[i]
        while nb:
            bit = nb & -nb
            h ^= BITS[pos[bit.bit_length() - 1]]
            nb ^= bit
        hadj[i] = h

    # Stronger lower bound on sparse/medium graphs: greedy clique in the
    # complement, always extending by the candidate of most complement
    # neighbours. (On dense graphs the bounds above usually settle it.)
    if deg_sum <= 14 * k:
        cand = full
        size = 0
        while cand:
            mm = cand
            bv = -1
            bd = -1
            while mm:
                bit = mm & -mm
                v = bit.bit_length() - 1
                d = (hadj[v] & cand).bit_count()
                if d > bd:
                    bd = d
                    bv = v
                mm ^= bit
            size += 1
            cand &= hadj[bv]
        if size > best:
            best = size

    nhadj = [~h for h in hadj]

    def expand(depth, cand):
        nonlocal best
        # Greedy colouring of the complement, one colour class at a time.
        classes = []
        p = cand
        while p:
            q = p
            cls = 0
            while q:
                bit = q & -q
                cls |= bit
                p ^= bit
                q ^= bit
                q &= nhadj[bit.bit_length() - 1]
            classes.append(cls)
        ci = len(classes) - 1
        while ci >= 0:
            if depth + ci + 1 <= best:
                return
            cls = classes[ci]
            while cls:
                bit = cls & -cls
                cls ^= bit
                if depth + ci + 1 <= best:
                    return
                new_cand = cand & hadj[bit.bit_length() - 1]
                if new_cand:
                    expand(depth + 1, new_cand)
                elif depth + 1 > best:
                    best = depth + 1
                cand ^= bit
            ci -= 1

    expand(0, full)
    return best


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    # Deterministic pick if the harness ever leaves more than one file
    # in the input directory: the first .in name in sorted order.
    name = next(entry for entry in sorted(os.listdir(in_dir))
                if entry.endswith(".in"))
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = list(map(int, fh.read().split()))
    answers = []
    idx = 1
    for _ in range(data[0]):
        n = data[idx]
        m = data[idx + 1]
        idx += 2
        adj = [0] * n
        seg = data[idx:idx + 2 * m]
        idx += 2 * m
        for u, v in zip(seg[::2], seg[1::2]):
            adj[u] |= BITS[v]
            adj[v] |= BITS[u]
        answers.append(str(n - mis_size(adj, (1 << n) - 1)))
    try:
        fh = open(os.path.join(out_dir, name[:-3] + ".out"), "w")
    except FileNotFoundError:
        os.makedirs(out_dir, exist_ok=True)
        fh = open(os.path.join(out_dir, name[:-3] + ".out"), "w")
    with fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()

"""Solvers for GamePigeon Anagrams and Word Bites (letters typed in, or read off screen)."""

from collections import Counter

# Anagrams points by word length (6-letter mode).
ANAGRAM_POINTS = {3: 100, 4: 400, 5: 1200, 6: 2000, 7: 3000}
# Word Bites uses the same table as Word Hunt.
BITES_POINTS = {3: 100, 4: 400, 5: 800, 6: 1400, 7: 1800, 8: 2200, 9: 2600}


def anagram_points(w):
    return ANAGRAM_POINTS.get(len(w), 0)


def bites_points(w):
    return BITES_POINTS.get(len(w), 0)


# --------------------------------------------------------------------------
# Anagrams: every word that uses some of the given letters (each at most once).
# --------------------------------------------------------------------------

def solve_anagrams(letters, trie):
    letters = letters.lower()
    avail = Counter(letters)
    found = set()

    def walk(node):
        if node.word:
            found.add(node.word)
        for ch, kid in node.kids.items():
            if avail[ch] > 0:
                avail[ch] -= 1
                walk(kid)
                avail[ch] += 1

    walk(trie)
    return sorted(found, key=lambda w: (-len(w), w))


# --------------------------------------------------------------------------
# Word Bites.
#
# Pieces are single letters ("a"), horizontal pairs ("ab", a left of b) and
# vertical pairs ("a/b", a above b). A horizontal word is a row of pieces:
# singles give 1 letter, horizontal pairs give both letters, and a vertical
# pair standing in the row gives one of its letters. Vertical words are the
# same with the directions swapped. Each piece is used once per word.
# Returns {word: (direction, [piece strings in order])}.
# --------------------------------------------------------------------------

def parse_bites(text):
    """Typed pieces -> list of (kind, letters): kind s=single, h=side by side, v=stacked."""
    pieces = []
    for tok in text.lower().replace(",", " ").split():
        if "/" in tok:
            a, b = tok.split("/", 1)
            pieces.append(("v", (a, b)))
        elif len(tok) == 2:
            pieces.append(("h", (tok[0], tok[1])))
        elif len(tok) == 1:
            pieces.append(("s", (tok,)))
        else:
            raise ValueError(f"bad piece {tok!r}: use a, ab (side by side) or a/b (stacked)")
    return pieces


def piece_label(piece):
    kind, letters = piece
    return "/".join(letters) if kind == "v" else "".join(letters)


def solve_bites(pieces, trie, max_h=8, max_v=9):
    """Returns {word: (direction, [(piece_index, choice), ...])}. choice is None
    when the piece gives all its letters, else 0/1 for which letter of a pair
    lies on the word's line."""
    found = {}

    def run(direction, max_len):
        long_kind = "h" if direction == "across" else "v"
        used = [False] * len(pieces)

        def walk(node, length, path):
            if node.word and node.word not in found:
                found[node.word] = (direction, list(path))
            if length >= max_len:
                return
            tried = set()
            for i, (kind, letters) in enumerate(pieces):
                if used[i]:
                    continue
                if kind == "s" or kind == long_kind:
                    options = [(letters, None)]
                else:
                    options = [((letters[0],), 0), ((letters[1],), 1)]
                for opt, choice in options:
                    key = (kind == "s" or kind == long_kind, opt)
                    if key in tried or length + len(opt) > max_len:
                        continue
                    tried.add(key)
                    n = node
                    for ch in opt:
                        n = n.kids.get(ch)
                        if n is None:
                            break
                    if n is None:
                        continue
                    used[i] = True
                    path.append((i, choice))
                    walk(n, length + len(opt), path)
                    path.pop()
                    used[i] = False

        walk(trie, 0, [])

    run("across", max_h)
    run("down", max_v)
    return found


def describe_path(pieces, path):
    out = []
    for i, choice in path:
        lab = piece_label(pieces[i])
        if choice is not None:
            lab += f"[{pieces[i][1][choice]}]"
        out.append(lab)
    return " + ".join(out)


# --------------------------------------------------------------------------
# Word Bites screen reading
# --------------------------------------------------------------------------

BITES_COLS, BITES_ROWS = 8, 9


def find_bites(img):
    """Locate the Word Bites board and its pieces. Returns None if not Word Bites."""
    import numpy as np
    from scipy import ndimage
    from wordhunt import tile_mask

    a = np.asarray(img).astype(np.int16)
    H, W = a.shape[:2]
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    board_blue = (b > 150) & (b < 205) & (r > 90) & (r < 135) & (b - r > 45)
    tiles = tile_mask(a.astype(np.uint8))
    area = board_blue | ndimage.binary_fill_holes(tiles)
    rows = np.nonzero(area.mean(1) > 0.25)[0]
    cols = np.nonzero(area.mean(0) > 0.2)[0]
    if len(rows) < H * 0.2 or len(cols) < W * 0.5:
        return None
    # Longest run of board rows/cols.
    def longest(idx):
        best, cur = (idx[0], idx[0]), [idx[0], idx[0]]
        for v in idx[1:]:
            if v - cur[1] <= 3:
                cur[1] = v
            else:
                cur = [v, v]
            if cur[1] - cur[0] > best[1] - best[0]:
                best = tuple(cur)
        return best
    y0, y1 = longest(rows)
    x0, x1 = longest(cols)
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    cell = bw / BITES_COLS
    if not (0.8 < bh / (cell * BITES_ROWS) < 1.2):
        return None
    cell_y = bh / BITES_ROWS

    mask = ndimage.binary_fill_holes(tiles[y0:y1 + 1, x0:x1 + 1])
    mask = ndimage.binary_opening(mask, iterations=2)
    labels, n = ndimage.label(mask)
    pieces = []
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        h = (sl[0].stop - sl[0].start) / cell_y
        w = (sl[1].stop - sl[1].start) / cell
        if h < 0.6 or w < 0.6:
            continue
        cw, ch = max(1, round(w)), max(1, round(h))
        if (cw, ch) not in ((1, 1), (2, 1), (1, 2)):
            continue
        c = int(round(sl[1].start / cell - 0.05 * cw))
        rr = int(round(sl[0].start / cell_y - 0.05 * ch))
        kind = "s" if (cw, ch) == (1, 1) else ("h" if cw == 2 else "v")
        cells = [(rr, c)] if kind == "s" else ([(rr, c), (rr, c + 1)] if kind == "h" else [(rr, c), (rr + 1, c)])
        pieces.append({"kind": kind, "cells": cells})
    if len(pieces) < 6:
        return None
    return {"x0": x0, "y0": y0, "cell": cell, "cell_y": cell_y, "pieces": pieces}


def cell_box(bd, r, c):
    return (bd["x0"] + c * bd["cell"], bd["y0"] + r * bd["cell_y"], bd["cell"], bd["cell_y"])


def read_bites(img, bd, tmpdir):
    import wordhunt
    boxes, owners = [], []
    for k, p in enumerate(bd["pieces"]):
        for (r, c) in p["cells"]:
            boxes.append(cell_box(bd, r, c))
            owners.append(k)
    letters = []
    for start in range(0, len(boxes), 8):
        letters += wordhunt.read_tiles(img, boxes[start:start + 8], tmpdir, f"b{start}")
    out = [[] for _ in bd["pieces"]]
    for k, ch in zip(owners, letters):
        out[k].append(ch)
    return [(p["kind"], tuple(l)) for p, l in zip(bd["pieces"], out)]


# --------------------------------------------------------------------------
# Word Bites auto-play planner
# --------------------------------------------------------------------------

def plan_word(direction, path, pieces, positions, rows=BITES_ROWS, cols=BITES_COLS):
    """Find where to build a word. positions: list of anchor (r, c) per piece.
    Returns [(piece_index, new_anchor)] moves in a safe order, or None."""
    def cells_of(i, anchor):
        kind = pieces[i][0]
        r, c = anchor
        if kind == "s":
            return [(r, c)]
        if kind == "h":
            return [(r, c), (r, c + 1)]
        return [(r, c), (r + 1, c)]

    best = None
    word_ids = {i for i, _ in path}
    length = sum(len(pieces[i][1]) if ch is None else 1 for i, ch in path)
    lines = range(rows) if direction == "across" else range(cols)
    along = cols if direction == "across" else rows
    for line in lines:
        for start in range(0, along - length + 1):
            targets = {}
            pos = start
            for i, ch in path:
                if direction == "across":
                    if ch is None:
                        anchor = (line, pos)
                    else:
                        anchor = (line - ch, pos)
                else:
                    if ch is None:
                        anchor = (pos, line)
                    else:
                        anchor = (pos, line - ch)
                pos += len(pieces[i][1]) if ch is None else 1
                targets[i] = anchor
            ok = True
            occupied = {}
            for j, a in enumerate(positions):
                for cc in cells_of(j, a):
                    occupied[cc] = j
            need = set()
            for i, a in targets.items():
                for (r, c) in cells_of(i, a):
                    if not (0 <= r < rows and 0 <= c < cols):
                        ok = False
                    need.add((r, c))
            if not ok:
                continue
            # Ends of the word must not touch other letters.
            if direction == "across":
                ends = [(line, start - 1), (line, start + length)]
            else:
                ends = [(start - 1, line), (start + length, line)]
            blockers = need | set(e for e in ends)
            if any(occupied.get(cc) is not None and occupied[cc] not in word_ids for cc in blockers):
                continue
            # Order the moves so each lands on free cells.
            moves, pending = [], [i for i in targets if positions[i] != targets[i]]
            cur = {cc: j for cc, j in occupied.items()}
            progress = True
            while pending and progress:
                progress = False
                for i in list(pending):
                    tc = cells_of(i, targets[i])
                    if all(cur.get(cc) in (None, i) for cc in tc):
                        for cc in cells_of(i, positions[i] if i not in dict(moves) else dict(moves)[i]):
                            if cur.get(cc) == i:
                                del cur[cc]
                        for cc in tc:
                            cur[cc] = i
                        moves.append((i, targets[i]))
                        pending.remove(i)
                        progress = True
            if pending:
                continue
            if best is None or len(moves) < len(best):
                best = moves
                if len(best) == 0:
                    return best
    return best


def print_list(words, points_fn, limit, title):
    total = sum(points_fn(w) for w in words)
    print(f"\n{title}: {len(words)} words, {total:,} points if you get them all\n")
    shown = words if limit <= 0 else words[:limit]
    by_len = {}
    for w in shown:
        by_len.setdefault(len(w), []).append(w)
    for n in sorted(by_len, reverse=True):
        print(f"{n} letters ({points_fn('x' * n)} pts each):")
        line = "   "
        for w in by_len[n]:
            if len(line) + len(w) + 2 > 90:
                print(line)
                line = "   "
            line += w.upper() + "  "
        if line.strip():
            print(line)
    if limit > 0 and len(words) > limit:
        print(f"\n...and {len(words) - limit} more (use --limit 0 to see all)")


# --------------------------------------------------------------------------
# Anagrams screen reading
# --------------------------------------------------------------------------

def find_anagrams(img):
    """A single row of 6-7 same-size letter tiles near the bottom = Anagrams."""
    import numpy as np
    from scipy import ndimage
    from wordhunt import tile_mask

    a = np.asarray(img)
    H, W = a.shape[:2]
    mask = ndimage.binary_opening(ndimage.binary_fill_holes(tile_mask(a)), iterations=2)
    labels, n = ndimage.label(mask)
    boxes = []
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        h = sl[0].stop - sl[0].start
        w = sl[1].stop - sl[1].start
        if w < W * 0.08 or w > W * 0.2 or not (0.75 < w / h < 1.33):
            continue
        boxes.append((sl[1].start, sl[0].start, w, h))
    if len(boxes) < 5:
        return None
    # Biggest set sharing a row.
    best = []
    for b in boxes:
        row = [o for o in boxes if abs(o[1] - b[1]) < b[3] * 0.3 and abs(o[2] - b[2]) < b[2] * 0.2]
        if len(row) > len(best):
            best = row
    if not (5 <= len(best) <= 7) or len(best) != len(boxes):
        return None
    if best[0][1] < H * 0.55:
        return None
    best.sort()
    return {"tiles": best}


def find_text(img_path, target):
    """Find a word on screen with Vision. Returns its box in image px or None."""
    import Vision
    from Foundation import NSURL
    from PIL import Image
    W, H = Image.open(img_path).size
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(
        NSURL.fileURLWithPath_(img_path), None)
    handler.performRequests_error_([req], None)
    for obs in req.results() or []:
        c = obs.topCandidates_(1)
        if c and target.lower() in str(c[0].string()).lower():
            bb = obs.boundingBox()  # normalised, origin bottom-left
            x = bb.origin.x * W
            y = (1 - bb.origin.y - bb.size.height) * H
            return (x, y, bb.size.width * W, bb.size.height * H)
    return None


def read_anagram_letters(img, tiles, tmpdir):
    import wordhunt
    return wordhunt.read_tiles(img, tiles, tmpdir, "a")


def plan_anagram(word, letters):
    """Which tile index to tap for each letter of the word."""
    free = list(range(len(letters)))
    taps = []
    for ch in word:
        for k in free:
            if letters[k] == ch:
                taps.append(k)
                free.remove(k)
                break
        else:
            return None
    return taps

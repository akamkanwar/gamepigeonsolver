#!/usr/bin/env python3
"""
Word Hunt (GamePigeon) solver for iPhone Mirroring on macOS.

It watches the iPhone Mirroring window, notices when a Word Hunt board
is on screen, reads the letters with Apple's built-in text recognition
(Vision), and lists every word it can find, best scoring first.

Usage:
    python3 wordhunt.py            # watch mode: solve each new board it sees
    python3 wordhunt.py --once     # solve the board on screen right now and exit
    python3 wordhunt.py --play     # also swipe the words in for you (see README)
    python3 wordhunt.py --board "abcdefghijklmnop"   # solve a typed board, no screen needed
    python3 wordhunt.py --debug    # save screenshots/masks to ./debug for tuning

Press Ctrl+C to quit.
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
WINDOW_OWNER = "iPhone Mirroring"
MIN_LEN = 3
# GamePigeon Word Hunt points by word length.
POINTS = {3: 100, 4: 400, 5: 800, 6: 1400, 7: 1800, 8: 2200}


def word_points(w):
    n = len(w)
    if n >= 9:
        return 2200 + 400 * (n - 8)
    return POINTS.get(n, 0)


# --------------------------------------------------------------------------
# Dictionary + solver
# --------------------------------------------------------------------------

class Trie:
    __slots__ = ("kids", "word")

    def __init__(self):
        self.kids = {}
        self.word = None


def load_trie(path, max_len=16):
    root = Trie()
    with open(path) as f:
        for line in f:
            w = line.strip().lower()
            if len(w) < MIN_LEN or len(w) > max_len or not w.isalpha():
                continue
            node = root
            for ch in w:
                node = node.kids.setdefault(ch, Trie())
            node.word = w
    return root


def solve(grid, trie):
    """grid: list of rows, each a list of tile strings ('a', or 'qu').
    Returns {word: path} where path is a list of (row, col)."""
    rows, cols = len(grid), len(grid[0])
    found = {}

    def walk(node, r, c, path, seen):
        tile = grid[r][c]
        if not tile or tile == "?":
            return
        for ch in tile:
            node = node.kids.get(ch)
            if node is None:
                return
        path.append((r, c))
        seen.add((r, c))
        if node.word and node.word not in found:
            found[node.word] = list(path)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = r + dr, c + dc
                if (dr or dc) and 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in seen:
                    walk(node, nr, nc, path, seen)
        path.pop()
        seen.discard((r, c))

    for r in range(rows):
        for c in range(cols):
            walk(trie, r, c, [], set())
    return found


COMMON = set()


def load_common():
    path = os.path.join(HERE, "common.txt")
    if os.path.exists(path):
        with open(path) as f:
            COMMON.update(w.strip() for w in f)


def ranked(found):
    return sorted(found.items(), key=lambda kv: (-word_points(kv[0]), kv[0]))


def play_order(words, points):
    """Everyday words first (the game's dictionary is smaller than ours),
    biggest scores first within each group."""
    return sorted(words, key=lambda w: (w not in COMMON, -points(w), w))


# --------------------------------------------------------------------------
# Window capture (macOS)
# --------------------------------------------------------------------------

def find_window():
    """Return (window_id, (x, y, w, h) in screen points) for iPhone Mirroring."""
    import Quartz
    opts = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
    best = None
    for win in Quartz.CGWindowListCopyWindowInfo(opts, Quartz.kCGNullWindowID) or []:
        if win.get("kCGWindowOwnerName") != WINDOW_OWNER:
            continue
        if win.get("kCGWindowLayer", 0) != 0:
            continue
        b = win["kCGWindowBounds"]
        rect = (float(b["X"]), float(b["Y"]), float(b["Width"]), float(b["Height"]))
        if rect[2] < 100 or rect[3] < 100:
            continue
        if best is None or rect[2] * rect[3] > best[1][2] * best[1][3]:
            best = (int(win["kCGWindowNumber"]), rect)
    return best


def capture(window_id, path):
    r = subprocess.run(["screencapture", "-x", "-o", "-l", str(window_id), path],
                       capture_output=True)
    if r.returncode != 0 or not os.path.exists(path) or os.path.getsize(path) == 0:
        return None
    return Image.open(path).convert("RGB")


# --------------------------------------------------------------------------
# Board detection
# --------------------------------------------------------------------------

def tile_mask(arr):
    """Pixels that look like Word Hunt's cream/beige letter tiles."""
    r = arr[..., 0].astype(np.int16)
    g = arr[..., 1].astype(np.int16)
    b = arr[..., 2].astype(np.int16)
    return (r > 185) & (g > 160) & (r - b > 25) & (b > 70) & (np.abs(r - g) < 60)


def _cluster_1d(values, gap):
    values = sorted(values)
    groups = [[values[0]]]
    for v in values[1:]:
        if v - groups[-1][-1] > gap:
            groups.append([v])
        else:
            groups[-1].append(v)
    return [float(np.mean(g)) for g in groups], [len(g) for g in groups]


def find_board(img, debug_dir=None):
    """Find the NxN letter grid. Returns dict with tile boxes (in image px),
    or None if no Word Hunt board is visible."""
    from scipy import ndimage

    arr = np.asarray(img)
    H, W = arr.shape[:2]
    mask = tile_mask(arr)
    mask = ndimage.binary_fill_holes(mask)          # fill in the dark letters
    mask = ndimage.binary_opening(mask, iterations=2)
    labels, n = ndimage.label(mask)
    if debug_dir:
        Image.fromarray((mask * 255).astype(np.uint8)).save(os.path.join(debug_dir, "mask.png"))
    if n == 0:
        return None

    min_side = W * 0.06
    cands = []
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        h = sl[0].stop - sl[0].start
        w = sl[1].stop - sl[1].start
        if w < min_side or h < min_side or w > W * 0.3:
            continue
        if not (0.75 < w / h < 1.33):
            continue
        fill = (labels[sl] == i).mean()
        if fill < 0.7:
            continue
        cands.append((sl[1].start, sl[0].start, w, h))
    if len(cands) < 9:
        return None

    # Keep the biggest group of similar-sized squares.
    sizes = np.array([(c[2] + c[3]) / 2 for c in cands])
    best = []
    for s in sizes:
        grp = [c for c, z in zip(cands, sizes) if abs(z - s) <= 0.15 * s]
        if len(grp) > len(best):
            best = grp
    size = float(np.median([(c[2] + c[3]) / 2 for c in best]))

    xs, xcount = _cluster_1d([c[0] + c[2] / 2 for c in best], size * 0.5)
    ys, ycount = _cluster_1d([c[1] + c[3] / 2 for c in best], size * 0.5)
    # Drop stray rows/cols with only one or two tiles.
    xs = [x for x, k in zip(xs, xcount) if k >= 3]
    ys = [y for y, k in zip(ys, ycount) if k >= 3]
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    n = len(xs)

    boxes = []
    for y in ys:
        row = []
        for x in xs:
            hit = [c for c in best if abs(c[0] + c[2] / 2 - x) < size / 2 and abs(c[1] + c[3] / 2 - y) < size / 2]
            if not hit:
                return None
            row.append(hit[0])
        boxes.append(row)
    return {"n": n, "boxes": boxes, "size": size}


# --------------------------------------------------------------------------
# Letter reading (Apple Vision)
# --------------------------------------------------------------------------

FIXUPS = {"0": "o", "1": "i", "|": "i", "!": "i", "5": "s", "8": "b", "2": "z",
          "6": "g", "4": "a", "7": "t", "$": "s", "€": "e", "@": "a"}


def prep_tile(img, box):
    x, y, w, h = box
    m = 0.14
    crop = img.crop((int(x + w * m), int(y + h * m), int(x + w * (1 - m)), int(y + h * (1 - m))))
    g = np.asarray(crop.convert("L")).astype(np.float32)
    thr = (g.min() + g.max()) / 2
    bw = np.where(g < thr, 0, 255).astype(np.uint8)
    tile = Image.fromarray(bw)
    side = 160
    tile = tile.resize((side, int(side * tile.height / max(tile.width, 1))), Image.LANCZOS)
    canvas = Image.new("L", (side * 2, side * 2), 255)
    canvas.paste(tile, (side // 2, (side * 2 - tile.height) // 2))
    return canvas


def _vision_read(path, accurate=True):
    import Vision
    from Foundation import NSURL
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate if accurate
                             else Vision.VNRequestTextRecognitionLevelFast)
    req.setUsesLanguageCorrection_(False)
    req.setMinimumTextHeight_(0.05)
    handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(
        NSURL.fileURLWithPath_(path), None)
    ok, _err = handler.performRequests_error_([req], None)
    if not ok:
        return ""
    out = []
    for obs in req.results() or []:
        cands = obs.topCandidates_(1)
        if cands and len(cands):
            out.append(str(cands[0].string()))
    return "".join(out)


def clean_letter(text):
    t = "".join(FIXUPS.get(ch, ch) for ch in text.strip()).lower()
    t = "".join(ch for ch in t if ch.isalpha())
    if t.startswith("qu"):
        return "qu"
    if t == "q":
        return "q"
    return t[:1] if t else "?"


def read_tiles(img, boxes, tmpdir, tag="s"):
    """Read a list of letter tiles. First as one strip (Vision is much better
    at reading a row of letters than a lone one), then tile by tile for any
    that didn't come out."""
    tiles = [prep_tile(img, b) for b in boxes]
    side = tiles[0].width
    gap = side // 4
    strip = Image.new("L", (len(tiles) * (side // 2 + gap) + gap, side // 2 + 2 * gap), 255)
    for k, t in enumerate(tiles):
        small = t.crop((side // 4, side // 4, side * 3 // 4, side * 3 // 4))
        strip.paste(small, (gap + k * (side // 2 + gap), gap))
    sp = os.path.join(tmpdir, f"{tag}_strip.png")
    strip.save(sp)
    text = _vision_read(sp, True)
    text = "".join(FIXUPS.get(ch, ch) for ch in text if not ch.isspace()).lower()
    text = "".join(ch for ch in text if ch.isalpha())
    if len(text) == len(tiles):
        return list(text)
    out = []
    for k, t in enumerate(tiles):
        p = os.path.join(tmpdir, f"{tag}{k}.png")
        t.save(p)
        ch = clean_letter(_vision_read(p, True))
        if ch == "?":
            ch = clean_letter(_vision_read(p, False))
        if ch == "?":
            ch = guess_i(t)
        out.append(ch)
    return out


def read_letters(img, board, tmpdir, debug_dir=None):
    if not debug_dir:
        return [read_tiles(img, row, tmpdir, f"r{r}") for r, row in enumerate(board["boxes"])]
    grid = []
    for r, row in enumerate(board["boxes"]):
        out = []
        for c, box in enumerate(row):
            tile = prep_tile(img, box)
            p = os.path.join(tmpdir, f"t{r}{c}.png")
            tile.save(p)
            if debug_dir:
                tile.save(os.path.join(debug_dir, f"tile_{r}{c}.png"))
            letter = clean_letter(_vision_read(p, True))
            if letter == "?":
                letter = clean_letter(_vision_read(p, False))
            if letter == "?":
                # Vision is shy about lone glyphs; "I" in particular. A tall thin
                # dark blob with nothing else is almost always I.
                letter = guess_i(tile)
            out.append(letter)
        grid.append(out)
    return grid


def guess_i(tile):
    a = np.asarray(tile) < 128
    if a.sum() == 0:
        return "?"
    ys, xs = np.nonzero(a)
    h = ys.max() - ys.min() + 1
    w = xs.max() - xs.min() + 1
    return "i" if h > 2.5 * w else "?"


# --------------------------------------------------------------------------
# Optional auto-play (drags the mouse through each word)
# --------------------------------------------------------------------------

class Player:
    def __init__(self, win_rect, img_size, board, delay):
        self.wx, self.wy, ww, wh = win_rect
        self.scale = img_size[0] / ww
        self.board = board
        self.delay = delay
        self.last = None

    def center(self, r, c):
        x, y, w, h = self.board["boxes"][r][c]
        return (self.wx + (x + w / 2) / self.scale, self.wy + (y + h / 2) / self.scale)

    def px(self, x, y):
        """Image pixel -> screen point."""
        return (self.wx + x / self.scale, self.wy + y / self.scale)

    def tap(self, pt):
        import Quartz
        self._post(Quartz.kCGEventLeftMouseDown, pt)
        time.sleep(self.delay)
        self._post(Quartz.kCGEventLeftMouseUp, pt)
        time.sleep(self.delay)

    def drag(self, a, b, steps=8, delay=0.03):
        """Word Bites piece move, at the original (reliable) speed."""
        import Quartz
        self._post(Quartz.kCGEventMouseMoved, a)
        time.sleep(delay)
        self._post(Quartz.kCGEventLeftMouseDown, a)
        time.sleep(delay * 3)
        for i in range(1, steps + 1):
            p = (a[0] + (b[0] - a[0]) * i / steps, a[1] + (b[1] - a[1]) * i / steps)
            self._post(Quartz.kCGEventLeftMouseDragged, p)
            time.sleep(delay)
        time.sleep(delay * 2)
        self._post(Quartz.kCGEventLeftMouseUp, b)
        time.sleep(delay * 3)

    def _post(self, kind, pt):
        import Quartz
        ev = Quartz.CGEventCreateMouseEvent(None, kind, pt, Quartz.kCGMouseButtonLeft)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
        self.last = pt

    def user_moved_mouse(self):
        import Quartz
        if self.last is None:
            return False
        loc = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        return abs(loc.x - self.last[0]) > 25 or abs(loc.y - self.last[1]) > 25

    def swipe(self, path):
        import Quartz
        pts = [self.center(r, c) for r, c in path]
        self._post(Quartz.kCGEventMouseMoved, pts[0])
        time.sleep(self.delay)
        self._post(Quartz.kCGEventLeftMouseDown, pts[0])
        time.sleep(self.delay)
        for a, b in zip(pts, pts[1:]):
            steps = 4
            for i in range(1, steps + 1):
                p = (a[0] + (b[0] - a[0]) * i / steps, a[1] + (b[1] - a[1]) * i / steps)
                self._post(Quartz.kCGEventLeftMouseDragged, p)
                time.sleep(self.delay / steps)
            time.sleep(self.delay)
        self._post(Quartz.kCGEventLeftMouseUp, pts[-1])
        time.sleep(self.delay)


def activate_mirroring():
    subprocess.run(["osascript", "-e", f'tell application "{WINDOW_OWNER}" to activate'],
                   capture_output=True)
    time.sleep(0.4)


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def print_board(grid):
    for row in grid:
        print("   " + "  ".join(t.upper().ljust(2) for t in row))


def print_words(found, limit):
    items = ranked(found)
    total = sum(word_points(w) for w, _ in items)
    print(f"\n{len(items)} words, {total:,} points if you get them all\n")
    shown = items if limit <= 0 else items[:limit]
    by_len = {}
    for w, _ in shown:
        by_len.setdefault(len(w), []).append(w)
    for n in sorted(by_len, reverse=True):
        words = by_len[n]
        print(f"{n} letters ({word_points('x' * n)} pts each): ")
        line = "   "
        for w in words:
            if len(line) + len(w) + 2 > 90:
                print(line)
                line = "   "
            line += w.upper() + "  "
        if line.strip():
            print(line)
    if limit > 0 and len(items) > limit:
        print(f"\n...and {len(items) - limit} more (use --limit 0 to see all)")


def parse_board_string(s):
    s = s.strip().lower().replace(" ", "").replace(",", "")
    tiles = []
    i = 0
    while i < len(s):
        if s[i] == "q" and s[i + 1:i + 2] == "u":
            tiles.append("qu")
            i += 2
        else:
            tiles.append(s[i])
            i += 1
    n = int(round(len(tiles) ** 0.5))
    if n * n != len(tiles):
        raise ValueError(f"need a square number of letters, got {len(tiles)}")
    return [tiles[r * n:(r + 1) * n] for r in range(n)]


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def run_once(trie, args, state):
    import wordgames
    win = find_window()
    if not win:
        return "nowindow"
    wid, rect = win
    with tempfile.TemporaryDirectory() as tmp:
        shot = os.path.join(tmp, "shot.png")
        img = capture(wid, shot)
        if img is None:
            return "nocapture"
        if args.debug:
            img.save(os.path.join(args.debug, "shot.png"))
        thumb = np.asarray(img.resize((48, 96)).convert("L")).astype(np.int16)
        if state.get("thumb") is not None and np.abs(thumb - state["thumb"]).mean() < 4:
            return "same"

        game, data, letters = None, None, None
        board = find_board(img, args.debug)
        if board:
            game, data = "wordhunt", board
            letters = read_letters(img, board, tmp, args.debug)
        else:
            bd = wordgames.find_bites(img)
            if bd:
                game, data = "wordbites", bd
                letters = wordgames.read_bites(img, bd, tmp)
            else:
                ad = wordgames.find_anagrams(img)
                if ad:
                    game, data = "anagrams", ad
                    letters = wordgames.read_anagram_letters(img, ad["tiles"], tmp)
                    enter = wordgames.find_text(shot, "enter")
                    data["enter"] = enter
        if not game:
            state["thumb"] = None
            return "noboard"
    state["thumb"] = thumb

    if game == "wordhunt":
        key = game + "".join("".join(r) for r in letters)
    elif game == "wordbites":
        key = game + "".join(sorted("".join(l) for _, l in letters))
    else:
        key = game + "".join(sorted(letters))
    if key == state.get("key"):
        return "same"
    state["key"] = key
    print("\n" + "=" * 60)

    player = Player(rect, img.size, data if game == "wordhunt" else None, args.delay)
    if game == "wordhunt":
        play_wordhunt(letters, data, trie, args, player)
    elif game == "wordbites":
        play_wordbites(letters, data, trie, args, player)
    else:
        play_anagrams(letters, data, trie, args, player)
    return "solved"


def _save_tile(img, box, tmp, k):
    p = os.path.join(tmp, f"a{k}.png")
    prep_tile(img, box).save(p)
    return p


def _stopped(player):
    if player.user_moved_mouse():
        print("Mouse moved, stopped.")
        return True
    return False


def play_wordhunt(grid, board, trie, args, player):
    key = "".join("".join(r) for r in grid)
    print("Word Hunt board found:\n")
    print_board(grid)
    if "?" in key:
        print("\nI couldn't read every tile (shown as ?).")
        if sys.stdin.isatty() and not args.play:
            typed = input("Type the board row by row (e.g. abcdefghijklmnop), or Enter to skip the ?s: ").strip()
            if typed:
                try:
                    grid = parse_board_string(typed)
                except ValueError as e:
                    print(e)
    found = solve(grid, trie)
    print_words(found, args.limit)
    if args.play and found:
        print("\nPlaying words... move the mouse to stop.")
        activate_mirroring()
        played = 0
        for w in play_order(found, word_points):
            if _stopped(player):
                break
            player.swipe(found[w])
            played += 1
        print(f"Played {played} words.")


def play_wordbites(pieces, bd, trie, args, player):
    import wordgames
    print("Word Bites board found. Pieces: " + "  ".join(wordgames.piece_label(p).upper() for p in pieces))
    found = wordgames.solve_bites(pieces, trie)
    words = sorted(found, key=lambda w: (-len(w), w))
    wordgames.print_list(words, wordgames.bites_points, args.limit, "Word Bites")
    if not args.play:
        print("\nHow to build the top words:")
        for w in play_order(found, wordgames.bites_points)[:15]:
            d, path = found[w]
            print(f"   {w.upper():10} {d:6}  " + wordgames.describe_path(pieces, path))
        return
    print("\nPlaying words... move the mouse to stop.")
    activate_mirroring()
    positions = [p["cells"][0] for p in bd["pieces"]]

    def center(cell):
        x, y, w, h = wordgames.cell_box(bd, *cell)
        return player.px(x + w / 2, y + h / 2)

    # Greedy: of the next few best words, build the one with the most points
    # per piece moved. Words already on the board score again for free.
    todo = play_order(found, wordgames.bites_points)
    played = 0
    while todo:
        if _stopped(player):
            break
        best = None
        for k, w in enumerate(todo[:40]):
            d, path = found[w]
            moves = wordgames.plan_word(d, path, pieces, positions)
            if moves is None:
                continue
            common = 1.0 if w in COMMON else 0.3
            score = common * wordgames.bites_points(w) / (len(moves) + 0.5)
            if best is None or score > best[0]:
                best = (score, k, moves)
        if best is None:
            todo = todo[40:]
            continue
        _, k, moves = best
        todo.pop(k)
        for i, target in moves:
            player.drag(center(positions[i]), center(target))
            positions[i] = target
        played += 1
    print(f"Built {played} words.")


def play_anagrams(letters, ad, trie, args, player):
    import wordgames
    print("Anagrams found. Letters: " + " ".join(l.upper() for l in letters))
    if "?" in letters:
        print("Couldn't read every letter, so some words may be missing.")
    words = wordgames.solve_anagrams("".join(l for l in letters if l != "?"), trie)
    wordgames.print_list(words, wordgames.anagram_points, args.limit, "Anagrams")
    if not args.play:
        return
    if not ad.get("enter"):
        print("Couldn't find the ENTER button, so I can't play automatically.")
        return
    print("\nPlaying words... move the mouse to stop.")
    activate_mirroring()
    ex, ey, ew, eh = ad["enter"]
    enter = player.px(ex + ew / 2, ey + eh / 2)
    tiles = [player.px(x + w / 2, y + h / 2) for x, y, w, h in ad["tiles"]]
    played = 0
    for w in play_order(words, wordgames.anagram_points):
        if _stopped(player):
            break
        taps = wordgames.plan_anagram(w, letters)
        if taps is None:
            continue
        for k in taps:
            player.tap(tiles[k])
        player.tap(enter)
        played += 1
        time.sleep(max(0.06, args.delay * 4))
    print(f"Entered {played} words.")


def main():
    ap = argparse.ArgumentParser(description="GamePigeon word game solver for iPhone Mirroring")
    ap.add_argument("--once", action="store_true", help="solve the current screen and exit")
    ap.add_argument("--board", help="solve a typed board instead of reading the screen")
    ap.add_argument("--anagrams", metavar="LETTERS", help="solve Anagrams for these letters")
    ap.add_argument("--wordbites", metavar="PIECES",
                    help='solve Word Bites, e.g. "a t er s/t in o" (ab = side by side, a/b = stacked)')
    ap.add_argument("--snap", metavar="NAME", help="save a screenshot of iPhone Mirroring to screens/NAME.png")
    ap.add_argument("--play", action="store_true", help="play the words in automatically")
    ap.add_argument("--delay", type=float, default=0.015, help="seconds between input steps with --play (raise it if moves get missed)")
    ap.add_argument("--limit", type=int, default=80, help="max words to print (0 = all)")
    ap.add_argument("--words", default=os.path.join(HERE, "words.txt"), help="word list file")
    ap.add_argument("--debug", nargs="?", const=os.path.join(HERE, "debug"), help="save debug images")
    args = ap.parse_args()

    trie = load_trie(args.words)
    load_common()

    if args.anagrams or args.wordbites:
        import wordgames
        if args.anagrams:
            words = wordgames.solve_anagrams(args.anagrams, trie)
            wordgames.print_list(words, wordgames.anagram_points, args.limit, "Anagrams")
        if args.wordbites:
            found = wordgames.solve_bites(*wordgames.parse_bites(args.wordbites), trie)
            words = sorted(found, key=lambda w: (-len(w), w))
            wordgames.print_list(words, wordgames.bites_points, args.limit, "Word Bites")
            print("\nHow to build the top words:")
            for w in words[:15]:
                d, parts = found[w]
                print(f"   {w.upper():10} {d:6}  " + " + ".join(parts))
        return

    if args.snap:
        win = find_window()
        if not win:
            sys.exit("iPhone Mirroring window not found.")
        os.makedirs(os.path.join(HERE, "screens"), exist_ok=True)
        out = os.path.join(HERE, "screens", args.snap + ".png")
        if capture(win[0], out) is None:
            sys.exit("Capture failed: give Terminal Screen Recording permission.")
        print("Saved", out)
        return

    if args.board:
        grid = parse_board_string(args.board)
        print_board(grid)
        print_words(solve(grid, trie), args.limit)
        return

    if sys.platform != "darwin":
        sys.exit("Screen reading only works on macOS. Use --board to solve a typed board.")
    if args.debug:
        os.makedirs(args.debug, exist_ok=True)

    state = {}
    last_status = None
    messages = {
        "nowindow": "Waiting for the iPhone Mirroring window...",
        "nocapture": "Can't capture the screen. Give your terminal Screen Recording permission "
                     "(System Settings > Privacy & Security > Screen & System Audio Recording).",
        "noboard": "iPhone Mirroring is open. Waiting for Word Hunt, Word Bites or Anagrams...",
    }
    try:
        while True:
            status = run_once(trie, args, state)
            if args.once:
                if status != "solved":
                    print(messages.get(status, status))
                return
            if status in messages and status != last_status:
                print(messages[status])
            # Forget the last board once no board has been seen for a few
            # seconds, so a rematch with the same letters still gets solved.
            state["misses"] = state.get("misses", 0) + 1 if status == "noboard" else 0
            if state["misses"] >= 6:
                state.pop("key", None)
            last_status = status if status != "same" else last_status
            time.sleep(0.7)
    except KeyboardInterrupt:
        print("\nBye.")


if __name__ == "__main__":
    main()

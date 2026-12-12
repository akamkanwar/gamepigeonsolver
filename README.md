# GamePigeon word game solver (iPhone Mirroring)

Watches the iPhone Mirroring window. When a Word Hunt, Word Bites or Anagrams
game shows up, it works out which game it is, reads the letters and prints every
word it can find. With `--play` it also plays them for you.

## Run it

Open Terminal and run:

    cd ~/Documents/wordhunt
    bash run.sh

The first run installs what it needs (takes a minute). Then start a Word Hunt game
on your mirrored iPhone and the word list appears in Terminal. Leave it running
between games; each new board gets solved. Ctrl+C quits.

## Permissions (one time)

macOS will ask for **Screen Recording** for Terminal the first time. Allow it in
System Settings > Privacy & Security > Screen & System Audio Recording, then
quit and reopen Terminal.

## Options

    bash run.sh --once                 solve what's on screen now and exit
    bash run.sh --limit 0              print every word, not just the top 80
    bash run.sh --board abcdefghijklmnop   solve a typed board (rows left to right)
    bash run.sh --play                 also swipe the words in for you
    bash run.sh --debug                save screenshots to ./debug if it can't find the board

`--play` needs **Accessibility** permission for Terminal too (same Privacy &
Security page). It drags the mouse through each word in the iPhone Mirroring
window. Moving the mouse yourself stops it. If swipes get missed, slow it down,
e.g. `--play --delay 0.06`.

## Typing letters in by hand

    bash run.sh --anagrams retain
    bash run.sh --wordbites "s t a r/e in g o l/d ca"

For Word Bites, type each piece separated by spaces: `a` for a single letter,
`in` for a side-by-side pair, `r/e` for a stacked pair (r on top). It lists the
words and how to build each one.

## Helping me add screen reading for more games

Open a game in iPhone Mirroring and run, for example:

    bash run.sh --snap anagrams

This saves the screen to `screens/anagrams.png` so I can teach the program to
recognise that game.

## Notes

- The word list is ENABLE (172k words). Word Hunt's own dictionary is a bit
  different, so a few obscure words may be rejected in game.
- If a letter can't be read it shows as `?` and you're asked to type the board.

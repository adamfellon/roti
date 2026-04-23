#!/usr/bin/env python3
"""
Rotisserie MTG Draft Simulator

Rules (https://luckypaper.co/resources/formats/rotisserie/):
  - The ENTIRE cube pool is laid face-up before the first pick.
  - Players pick one card per turn from the shared face-up pool.
  - Pick order is a snake (1-2-…-8-8-…-2-1 repeating).
  - Every card is visible at all times — no hidden information.
  - Once a card is taken it is removed from the pool.

AI behavior:
  - Scores each card using ELO + mainboard-rate + pick-rate from playtest data.
  - After ~4 picks each AI commits to its two most-represented colors and
    applies a large bonus to cards in those colors going forward.
  - Occasionally hate-drafts a high-value card from an opponent's colors.
  - Per-player weight randomisation + gaussian noise adds variability.
"""

from __future__ import annotations

import csv
import os
import random
import sys
from collections import Counter
from dataclasses import dataclass, field


# ── constants ────────────────────────────────────────────────────────────────

CARDS_PER_PLAYER = 45
NUM_PLAYERS = 8
PAGE_SIZE = 20

AI_NAMES = ["Ajani", "Jace", "Liliana", "Chandra", "Garruk", "Nissa", "Teferi"]

ELO_MIN = 800
ELO_RANGE = 1100  # 800-1900 observed range

# Cube file is organised W → U → B → R → G → Colorless/Multi → Lands.
# Each tuple is (first card in that section, color label).
SECTION_LANDMARKS = [
    ("Faerie Guidemother",       "W"),
    ("Faerie Seer",              "U"),
    ("Changeling Outcast",       "B"),
    ("Clockwork Percussionist",  "R"),
    ("Oliphaunt",                "G"),
    ("Gingerbrute",              "C"),   # colorless / multi / artifact
    ("Idyllic Beachfront",       "L"),   # lands
]

COLOR_LABEL = {
    "W": "White",
    "U": "Blue",
    "B": "Black",
    "R": "Red",
    "G": "Green",
    "C": "Colorless/Multi",
    "L": "Lands",
}

# Colors where a player can build decks (not lands / colorless for archetype)
DRAFT_COLORS = ("W", "U", "B", "R", "G")

# Picks before an AI locks in its color pair
COMMIT_AFTER = 4

# Score bonuses/penalties applied once an AI is colour-committed
COLOR_BONUS_PRIMARY   =  35.0
COLOR_BONUS_SECONDARY =  15.0
COLOR_PENALTY_OFF     = -20.0

# Probability that an AI hate-drafts instead of taking its best card
HATE_DRAFT_PROB = 0.08


# ── data loading ─────────────────────────────────────────────────────────────

def load_card_list(filepath: str) -> list[str]:
    cards = []
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                cards.append(line)
    return cards


def load_playtest_data(filepath: str) -> dict[str, dict]:
    data: dict[str, dict] = {}
    with open(filepath, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            data[row["card"]] = {
                "elo":       float(row["elo"]),
                "mainboard": float(row["mainboard"]),
                "pickrate":  float(row["pickrate"]),
            }
    return data


def assign_card_colors(cards: list[str]) -> dict[str, str]:
    """Assign a color label to each card using section-landmark detection."""
    landmark_map = dict(SECTION_LANDMARKS)
    current = "W"
    color_map: dict[str, str] = {}
    for card in cards:
        if card in landmark_map:
            current = landmark_map[card]
        color_map[card] = current
    return color_map


# ── AI data ──────────────────────────────────────────────────────────────────

@dataclass
class AIPersonality:
    elo_weight:       float   # 0.5–1.5
    mainboard_weight: float   # 0.5–1.5
    pickrate_weight:  float   # 0.5–1.5
    noise_sigma:      float   # gaussian noise std-dev on 0-100 score scale
    committed_colors: tuple[str, str] | None = None  # set after COMMIT_AFTER picks


def make_personality() -> AIPersonality:
    return AIPersonality(
        elo_weight=random.uniform(0.5, 1.5),
        mainboard_weight=random.uniform(0.5, 1.5),
        pickrate_weight=random.uniform(0.5, 1.5),
        noise_sigma=random.uniform(3.0, 10.0),
    )


@dataclass
class Player:
    name: str
    is_human: bool
    picks: list[str] = field(default_factory=list)
    personality: AIPersonality | None = None


# ── AI logic ─────────────────────────────────────────────────────────────────

def derive_color_pair(picks: list[str], color_map: dict[str, str]) -> tuple[str, str]:
    """Return the two most-picked WUBRG colors from a player's current picks."""
    counts = Counter(
        color_map[c] for c in picks if color_map.get(c) in DRAFT_COLORS
    )
    # Pad with random colors if not enough data yet
    for col in random.sample(list(DRAFT_COLORS), len(DRAFT_COLORS)):
        if col not in counts:
            counts[col] = 0
    top = [col for col, _ in counts.most_common()]
    return (top[0], top[1])


def raw_score(card: str, pdata: dict, p: AIPersonality) -> float:
    """Base composite score on ~0-100 scale, before color bonuses."""
    if card in pdata:
        d = pdata[card]
        elo_norm = max(0.0, (d["elo"] - ELO_MIN) / ELO_RANGE)
        mb = d["mainboard"]
        pr = min(d["pickrate"] / 0.35, 1.0)
    else:
        elo_norm, mb, pr = 0.3, 0.5, 0.3

    return (
        p.elo_weight       * elo_norm * 33.0
        + p.mainboard_weight * mb       * 33.0
        + p.pickrate_weight  * pr       * 33.0
    )


def score_for_player(
    card: str,
    player: Player,
    pdata: dict,
    color_map: dict[str, str],
) -> float:
    assert player.personality is not None
    p = player.personality
    s = raw_score(card, pdata, p)

    card_color = color_map.get(card, "C")
    if p.committed_colors and card_color in DRAFT_COLORS:
        pri, sec = p.committed_colors
        if card_color == pri:
            s += COLOR_BONUS_PRIMARY
        elif card_color == sec:
            s += COLOR_BONUS_SECONDARY
        else:
            s += COLOR_PENALTY_OFF

    return s + random.gauss(0, p.noise_sigma)


def best_hate_target(
    player: Player,
    available: list[str],
    pdata: dict,
    color_map: dict[str, str],
    all_players: list["Player"],
) -> str | None:
    """Find the highest-value card in an opponent's committed color pair."""
    assert player.personality is not None
    my_colors = set(player.personality.committed_colors or ())
    opponent_colors: set[str] = set()
    for op in all_players:
        if op is player or op.personality is None:
            continue
        if op.personality.committed_colors:
            for c in op.personality.committed_colors:
                if c not in my_colors:
                    opponent_colors.add(c)

    targets = [
        c for c in available
        if color_map.get(c) in opponent_colors
    ]
    if not targets:
        return None

    p = player.personality
    return max(targets, key=lambda c: raw_score(c, pdata, p))


def ai_pick(
    player: Player,
    available: list[str],
    pdata: dict,
    color_map: dict[str, str],
    all_players: list["Player"],
) -> str:
    assert player.personality is not None
    p = player.personality

    # Commit to a color pair once we have enough data
    if p.committed_colors is None and len(player.picks) >= COMMIT_AFTER:
        p.committed_colors = derive_color_pair(player.picks, color_map)

    # Occasional hate draft
    if (
        p.committed_colors is not None
        and random.random() < HATE_DRAFT_PROB
    ):
        target = best_hate_target(player, available, pdata, color_map, all_players)
        if target:
            return target

    return max(
        available,
        key=lambda c: score_for_player(c, player, pdata, color_map),
    )


# ── draft order ───────────────────────────────────────────────────────────────

def snake_order(num_players: int, total_picks: int) -> list[int]:
    """Snake draft: 0-1-…-(N-1)-(N-1)-…-1-0 repeating."""
    order: list[int] = []
    fwd = list(range(num_players))
    bwd = list(reversed(range(num_players)))
    rnd = 0
    while len(order) < total_picks:
        order.extend(fwd if rnd % 2 == 0 else bwd)
        rnd += 1
    return order[:total_picks]


# ── terminal helpers ──────────────────────────────────────────────────────────

WIDTH = 74

def clear() -> None:
    os.system("cls" if os.name == "nt" else "clear")


def hr(char: str = "─", width: int = WIDTH) -> str:
    return char * width


def banner(text: str) -> None:
    print(hr("═"))
    print(f"  {text}")
    print(hr("═"))


def player_archetype(player: Player) -> str:
    """Human-readable archetype string for a player."""
    if player.personality and player.personality.committed_colors:
        pri, sec = player.personality.committed_colors
        return f"{pri}{sec}"
    return "??"


def show_standings(players: list[Player]) -> None:
    print(f"\n  {'Seat':<4} {'Player':<14} {'Picks':>5}  {'Arch':>4}  {'Last pick'}")
    print(f"  {hr('-', 66)}")
    for i, p in enumerate(players, 1):
        you    = " ←YOU" if p.is_human else ""
        arch   = player_archetype(p)
        last   = p.picks[-1] if p.picks else "—"
        print(f"  {i:<4} {p.name:<14} {len(p.picks):>5}  {arch:>4}  {last}{you}")
    print()


def show_pick_log(log: list[tuple[int, str, str, str]]) -> None:
    """Show picks (pick#, player, card, note) made since last human turn."""
    if not log:
        return
    print(f"\n  {'Pick':>4}  {'Player':<14} {'Card':<38} Note")
    print(f"  {hr('-', 66)}")
    for num, name, card, note in log:
        print(f"  {num:>4}  {name:<14} {card:<38} {note}")
    print()


def show_full_board(
    all_cards: list[str],
    color_map: dict[str, str],
    picked_by: dict[str, str],
    pdata: dict,
    section_filter: str | None = None,
) -> None:
    """Display the complete pool organised by colour section (rotisserie table)."""
    sections: dict[str, list[str]] = {k: [] for k in COLOR_LABEL}
    for card in all_cards:
        sections[color_map.get(card, "C")].append(card)

    for color_key, label in COLOR_LABEL.items():
        if section_filter and color_key != section_filter.upper():
            continue
        cards_in_section = sections[color_key]
        avail = sum(1 for c in cards_in_section if c not in picked_by)
        print(f"\n  ── {label} ({avail}/{len(cards_in_section)} available) " + "─" * 30)

        for card in cards_in_section:
            owner = picked_by.get(card)
            d = pdata.get(card)
            elo = f"{d['elo']:.0f}" if d else "   ?"
            if owner:
                print(f"  [{'taken':>6}] {card:<38} {elo:>5}  by {owner}")
            else:
                print(f"  {'':8} {card:<38} {elo:>5}")
    print()


def show_my_picks(player: Player, pdata: dict, color_map: dict[str, str]) -> None:
    banner(f"{player.name}'s picks  ({len(player.picks)}/{CARDS_PER_PLAYER})")
    color_counts: Counter = Counter()
    for i, card in enumerate(player.picks, 1):
        d = pdata.get(card)
        elo = f"ELO {d['elo']:.0f}" if d else ""
        col = color_map.get(card, "?")
        print(f"  {i:>2}. [{col}] {card:<38}  {elo}")
        color_counts[col] += 1
    print(f"\n  Colors: {dict(color_counts)}")
    print()


def show_available_page(
    cards: list[str],
    pdata: dict,
    color_map: dict[str, str],
    page: int,
    total_pages: int,
) -> None:
    start = page * PAGE_SIZE
    print(f"\n  {'#':<5} {'C':<3} {'Card':<38} {'ELO':>5}  {'MB%':>5}  {'PR%':>5}")
    print(f"  {hr('-', 66)}")
    for i, card in enumerate(cards[start : start + PAGE_SIZE], start + 1):
        d = pdata.get(card)
        col = color_map.get(card, "?")
        elo = f"{d['elo']:.0f}" if d else "   ?"
        mb  = f"{d['mainboard']*100:.0f}%" if d else "  ?"
        pr  = f"{d['pickrate']*100:.1f}%" if d else "  ?"
        print(f"  {i:<5} {col:<3} {card:<38} {elo:>5}  {mb:>5}  {pr:>5}")
    print(f"\n  Page {page + 1}/{total_pages}  ({len(cards)} cards)")


def prompt_commands() -> None:
    print(hr())
    print("  PICK  : card name or list number")
    print("  FILTER: s:<text>   c:<W|U|B|R|G|C|L>   SORT: sort:<elo|mainboard|pickrate|name>")
    print("  NAV   : n=next  p=prev page")
    print("  VIEW  : b=full board  b:<color>=board section  v=my picks  a=standings  q=quit")
    print(hr())


# ── human turn ────────────────────────────────────────────────────────────────

def sorted_filtered(
    available: list[str],
    pdata: dict,
    color_map: dict[str, str],
    search: str,
    color_filter: str,
    sort_by: str,
) -> list[str]:
    cards = available[:]
    if search:
        cards = [c for c in cards if search.lower() in c.lower()]
    if color_filter:
        cards = [c for c in cards if color_map.get(c, "").upper() == color_filter.upper()]
    if sort_by == "elo":
        cards.sort(key=lambda c: pdata.get(c, {}).get("elo", 0), reverse=True)
    elif sort_by == "mainboard":
        cards.sort(key=lambda c: pdata.get(c, {}).get("mainboard", 0), reverse=True)
    elif sort_by == "pickrate":
        cards.sort(key=lambda c: pdata.get(c, {}).get("pickrate", 0), reverse=True)
    else:
        cards.sort()
    return cards


def human_turn(
    player: Player,
    available: list[str],
    all_cards: list[str],
    pdata: dict,
    color_map: dict[str, str],
    picked_by: dict[str, str],
    players: list[Player],
    log: list[tuple[int, str, str, str]],
    pick_num: int,
    total_picks: int,
) -> str:
    search = ""
    color_filter = ""
    sort_by = "elo"
    page = 0

    while True:
        clear()
        banner(
            f"ROTISSERIE DRAFT  │  Pick {pick_num}/{total_picks}"
            f"  │  {player.name} — YOUR TURN"
        )

        if log:
            show_pick_log(log)

        filtered = sorted_filtered(
            available, pdata, color_map, search, color_filter, sort_by
        )
        total_pages = max(1, (len(filtered) + PAGE_SIZE - 1) // PAGE_SIZE)
        page = max(0, min(page, total_pages - 1))

        show_available_page(filtered, pdata, color_map, page, total_pages)

        # Status bar
        status_parts = [f"sort:{sort_by}"]
        if search:
            status_parts.append(f"filter:'{search}'")
        if color_filter:
            status_parts.append(f"color:{color_filter}")
        if player.picks:
            arch = player_archetype(player)
            status_parts.append(f"your arch:{arch}  picks:{len(player.picks)}")
        print("  " + "  │  ".join(status_parts))

        prompt_commands()
        cmd = input("  > ").strip()

        if not cmd:
            continue
        elif cmd.lower() == "q":
            print("Quitting draft.")
            sys.exit(0)
        elif cmd.lower() == "n":
            page = min(page + 1, total_pages - 1)
        elif cmd.lower() == "p":
            page = max(page - 1, 0)
        elif cmd.lower().startswith("s:"):
            search = cmd[2:].strip()
            color_filter = ""
            page = 0
        elif cmd.lower().startswith("c:"):
            color_filter = cmd[2:].strip().upper()
            search = ""
            page = 0
        elif cmd.lower().startswith("sort:"):
            v = cmd[5:].strip()
            sort_by = v if v in ("elo", "mainboard", "pickrate", "name") else "elo"
            page = 0
        elif cmd.lower() == "b":
            clear()
            show_full_board(all_cards, color_map, picked_by, pdata)
            input("  Press Enter to continue...")
        elif cmd.lower().startswith("b:"):
            sec = cmd[2:].strip()
            clear()
            show_full_board(all_cards, color_map, picked_by, pdata, section_filter=sec)
            input("  Press Enter to continue...")
        elif cmd.lower() == "v":
            clear()
            show_my_picks(player, pdata, color_map)
            input("  Press Enter to continue...")
        elif cmd.lower() == "a":
            clear()
            show_standings(players)
            input("  Press Enter to continue...")
        else:
            picked: str | None = None
            try:
                idx = int(cmd) - 1
                if 0 <= idx < len(filtered):
                    picked = filtered[idx]
                else:
                    print(f"  Number out of range.")
                    input("  Press Enter...")
                    continue
            except ValueError:
                needle = cmd.lower()
                matches = [c for c in available if needle in c.lower()]
                if len(matches) == 1:
                    picked = matches[0]
                elif len(matches) > 1:
                    # Prefer exact-name match
                    exact = [c for c in matches if c.lower() == needle]
                    if len(exact) == 1:
                        picked = exact[0]
                    else:
                        print(f"  {len(matches)} matches: {', '.join(matches[:6])}")
                        input("  Be more specific. Press Enter...")
                        continue
                else:
                    print(f"  No card matching '{cmd}'.")
                    input("  Press Enter...")
                    continue

            if picked:
                confirm = input(f"  Pick '{picked}'? (y/n): ").strip().lower()
                if confirm == "y":
                    return picked


# ── setup ─────────────────────────────────────────────────────────────────────

def setup_players(human_name: str) -> list[Player]:
    names = AI_NAMES[:]
    random.shuffle(names)
    players: list[Player] = [Player(name=human_name, is_human=True)]
    for i in range(NUM_PLAYERS - 1):
        players.append(
            Player(name=names[i], is_human=False, personality=make_personality())
        )
    random.shuffle(players)
    return players


def show_seating(players: list[Player]) -> None:
    banner("DRAFT SEATING  (snake order: seat 1 → 8 → 1 → …)")
    for i, p in enumerate(players, 1):
        you = "  ← YOU" if p.is_human else ""
        print(f"  Seat {i}: {p.name}{you}")
    print()


def save_results(players: list[Player], script_dir: str) -> None:
    clear()
    banner("DRAFT COMPLETE")
    for p in players:
        tag = "  (YOU)" if p.is_human else f"  [{player_archetype(p)}]"
        print(f"\n  {p.name}{tag}  ({len(p.picks)} cards)")
        for i, card in enumerate(p.picks, 1):
            print(f"    {i:>2}. {card}")

    human = next(p for p in players if p.is_human)
    out = os.path.join(script_dir, f"{human.name}_draft_picks.txt")
    with open(out, "w", encoding="utf-8") as f:
        for card in human.picks:
            f.write(card + "\n")
    print(f"\n  Your picks saved to: {out}")


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    cube_file  = os.path.join(script_dir, "MTGAArenaTimelessPauperCube.txt")
    csv_file   = os.path.join(script_dir, "mtg_cube_export.csv")

    clear()
    banner("ROTISSERIE MTG DRAFT SIMULATOR")
    print("  Loading cube list and playtest data...")

    all_cards    = load_card_list(cube_file)
    pdata        = load_playtest_data(csv_file)
    color_map    = assign_card_colors(all_cards)

    total_picks = CARDS_PER_PLAYER * NUM_PLAYERS
    if len(all_cards) < total_picks:
        print(f"  WARNING: {len(all_cards)} cards in cube, need {total_picks}.")
    all_cards = all_cards[:total_picks]

    missing = [c for c in all_cards if c not in pdata]
    print(f"  {len(all_cards)} cards loaded.  {len(missing)} without playtest data.")

    # Color breakdown
    section_counts: Counter = Counter(color_map[c] for c in all_cards)
    print("  Sections: " + "  ".join(
        f"{COLOR_LABEL[k]}={v}" for k, v in section_counts.items()
    ))

    human_name = input("\n  Enter your name: ").strip() or "Player"
    players    = setup_players(human_name)
    show_seating(players)
    input("  Press Enter to start the draft…")

    available  = all_cards[:]
    picked_by: dict[str, str] = {}          # card → player name
    order      = snake_order(NUM_PLAYERS, total_picks)
    log: list[tuple[int, str, str, str]] = []  # (pick#, name, card, note)

    for pick_num, player_idx in enumerate(order, 1):
        current = players[player_idx]

        if current.is_human:
            picked = human_turn(
                current, available, all_cards, pdata, color_map,
                picked_by, players, log, pick_num, total_picks,
            )
            log = []
        else:
            picked = ai_pick(current, available, pdata, color_map, players)
            p = current.personality
            note = ""
            if p and p.committed_colors:
                card_col = color_map.get(picked, "?")
                if card_col not in p.committed_colors:
                    note = f"hate-draft [{card_col}]"
                else:
                    note = f"arch:{p.committed_colors[0]}{p.committed_colors[1]}"
            log.append((pick_num, current.name, picked, note))

        available.remove(picked)
        current.picks.append(picked)
        picked_by[picked] = current.name

    save_results(players, script_dir)


if __name__ == "__main__":
    main()

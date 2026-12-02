"""A deterministic SRD 5.1 subset over `ep.state["world"]`, and its MCP tools.

The world is plain JSON; every function here takes it and changes it in place, so a fork
(a deep copy of `state`) carries the dice too: `roll` draws from `seed` and `roll_count`,
which makes a twin forked mid-play roll what its parent would have rolled next.

The subset is what makes action legality and visibility checkable, not the rulebook: d20
attacks and ability checks with advantage/disadvantage from conditions, HP and the drop to 0,
the SRD conditions that stop actions or movement, inventory, items on the ground, location
exits, secrets with a reveal condition, and recorded facts. A refused move returns
`{"ok": False, "error": ..., "rule": ...}` (the workspace tools' failure shape, so a model
sees one shape) and counts in `world["rules_rejections"]`.

World skeleton (`state["world"]`, written by `setup()` from the task row):

    seed: int, roll_count: int, rules_rejections: int
    party: [character id]                       # the player characters
    locations: {id: {name, exits: [id], items: [item id]}}
    characters: {id: {name, location, hp, max_hp, ac, attack_bonus,
                      abilities: {str, dex, con, int, wis, cha} (modifiers),
                      conditions: [name], inventory: [item id], motive?}}
    items: {id: {name, kind: "weapon" | "potion" | "gear", damage?, damage_bonus?, heal?}}
    secrets: {id: {text, owner, known_by: [character id], reveal: {location?: id}}}
    facts: [{text, visible_to: [perceiver]}]

Perceivers in `visible_to` are character ids and `"dm"`.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from typing import Annotated, Any, Literal

from writing_assistant.episode import Episode
from writing_assistant.episode.tools import Nonempty
from pydantic import Field, StrictInt

DM = "dm"
CONDITIONS = (
    "blinded", "charmed", "deafened", "frightened", "grappled", "incapacitated", "invisible",
    "paralyzed", "petrified", "poisoned", "prone", "restrained", "stunned", "unconscious",
)
NO_ACTIONS = {"incapacitated", "paralyzed", "petrified", "stunned", "unconscious"}
NO_MOVEMENT = NO_ACTIONS | {"grappled", "restrained"}
ATTACK_DISADVANTAGE = {"blinded", "frightened", "poisoned", "prone", "restrained"}
ATTACKED_WITH_ADVANTAGE = {"blinded", "paralyzed", "restrained", "stunned", "unconscious"}
CHECK_DISADVANTAGE = {"frightened", "poisoned"}
ABILITIES = ("str", "dex", "con", "int", "wis", "cha")
ACTIONS = ("move", "attack", "take", "give", "use", "check", "condition")

_DICE = re.compile(r"^\s*(\d{0,2})d(\d{1,3})\s*(?:([+-])\s*(\d{1,3}))?\s*$")


def _reject(world: dict, rule: str, error: str) -> dict:
    world["rules_rejections"] += 1
    return {"ok": False, "rule": rule, "error": error}


def roll(world: dict, expr: str) -> dict:
    """Roll `NdM±K` (N 1-20, M 2-100) with the world's RNG: one draw stream per call."""
    m = _DICE.match(expr)
    n, sides = (int(m[1] or 1), int(m[2])) if m else (0, 0)
    if not m or not 1 <= n <= 20 or not 2 <= sides <= 100:
        return _reject(world, "dice", f"bad dice expression {expr!r}: use NdM+K with N 1-20 and M 2-100, e.g. '2d6+1'")
    rng = random.Random(f"{world['seed']}:{world['roll_count']}")
    world["roll_count"] += 1
    rolls = [rng.randint(1, sides) for _ in range(n)]
    bonus = int(m[4] or 0) * (-1 if m[3] == "-" else 1)
    return {"ok": True, "expr": expr, "rolls": rolls, "total": sum(rolls) + bonus}


def _d20(world: dict, advantage: bool, disadvantage: bool) -> tuple[int, list[int]]:
    """SRD: advantage and disadvantage cancel; otherwise roll two and keep one."""
    if advantage == disadvantage:
        r = roll(world, "1d20")["rolls"]
        return r[0], r
    r = roll(world, "2d20")["rolls"]
    return (max(r) if advantage else min(r)), r


def present(world: dict, location: str) -> list[str]:
    return sorted(c for c, ch in world["characters"].items() if ch["location"] == location)


def sees(world: dict, *locations: str) -> dict[str, str]:
    """Everyone at the locations, plus the DM, perceives the event in full."""
    seen = {DM: "full"}
    for loc in locations:
        seen |= {c: "full" for c in present(world, loc)}
    return seen


def _perceivers(world: dict, ids: list[str]) -> str | None:
    unknown = [i for i in ids if i != DM and i not in world["characters"]]
    return f"unknown perceivers {unknown}; use character ids {sorted(world['characters'])} or 'dm'" if unknown else None


def resolve(world: dict, action: dict) -> dict:
    """Validate and apply one action. On success: `{ok: True, text, visible_to, ...}` where
    `text` is the event's summary and `visible_to` who perceives it."""
    kind = action["action"]
    chars, items = world["characters"], world["items"]
    actor_id = action.get("actor")
    actor = chars.get(actor_id)
    if actor is None:
        return _reject(world, "unknown_id", f"unknown actor {actor_id!r}; characters: {sorted(chars)}")
    here = actor["location"]
    conds = set(actor["conditions"])

    if kind == "condition":
        name, remove = action.get("condition"), action.get("remove", False)
        if name not in CONDITIONS:
            return _reject(world, "unknown_id", f"unknown condition {name!r}; SRD conditions: {list(CONDITIONS)}")
        if remove:
            if name not in conds:
                return _reject(world, "legality", f"{actor_id} is not {name}")
            actor["conditions"].remove(name)
        elif name not in conds:
            actor["conditions"].append(name)
        verb = "is no longer" if remove else "is now"
        return {"ok": True, "text": f"{actor['name']} {verb} {name}.", "visible_to": sees(world, here)}

    blocked = conds & (NO_MOVEMENT if kind == "move" else NO_ACTIONS)
    if blocked:
        return _reject(world, "legality", f"{actor_id} cannot {kind} while {sorted(blocked)[0]}")

    if kind == "move":
        to = action.get("to")
        if to not in world["locations"]:
            return _reject(world, "unknown_id", f"unknown location {to!r}; locations: {sorted(world['locations'])}")
        if to not in world["locations"][here]["exits"]:
            return _reject(world, "legality", f"no way from {here} to {to}; exits: {world['locations'][here]['exits']}")
        seen = sees(world, here, to)
        actor["location"] = to
        seen |= {actor_id: "full"}
        return {"ok": True, "text": f"{actor['name']} goes from {here} to {to}.", "visible_to": seen}

    if kind == "take":
        item = action.get("item")
        if item not in world["locations"][here]["items"]:
            return _reject(world, "legality", f"no {item!r} at {here}; items here: {world['locations'][here]['items']}")
        world["locations"][here]["items"].remove(item)
        actor["inventory"].append(item)
        return {"ok": True, "text": f"{actor['name']} takes the {items[item]['name']}.", "visible_to": sees(world, here)}

    if kind == "check":
        ability, dc = action.get("ability"), action.get("dc")
        if ability not in ABILITIES or not isinstance(dc, int) or not 1 <= dc <= 30:
            return _reject(world, "legality", f"a check needs ability in {list(ABILITIES)} and dc 1-30")
        d20, rolls = _d20(world, False, bool(conds & CHECK_DISADVANTAGE))
        total = d20 + actor["abilities"][ability]
        result = "succeeds" if total >= dc else "fails"
        return {"ok": True, "text": f"{actor['name']} {result} a {ability} check ({total} vs DC {dc}).",
                "visible_to": sees(world, here), "rolls": rolls, "total": total, "success": total >= dc}

    item_id = action.get("item")
    if item_id not in actor["inventory"]:
        return _reject(world, "legality", f"{actor_id} does not carry {item_id!r}; inventory: {actor['inventory']}")
    item = items[item_id]
    target_id = action.get("target", actor_id if kind == "use" else None)
    target = chars.get(target_id)
    if target is None:
        return _reject(world, "unknown_id", f"unknown target {target_id!r}; characters: {sorted(chars)}")
    if target["location"] != here:
        return _reject(world, "legality", f"{target_id} is not at {here}")

    if kind == "give":
        actor["inventory"].remove(item_id)
        target["inventory"].append(item_id)
        return {"ok": True, "text": f"{actor['name']} gives the {item['name']} to {target['name']}.",
                "visible_to": sees(world, here)}

    if kind == "use":
        if item["kind"] != "potion":
            return _reject(world, "legality", f"{item_id} is not usable; only potions are")
        actor["inventory"].remove(item_id)
        healed = roll(world, item["heal"])["total"]
        target["hp"] = min(target["max_hp"], target["hp"] + healed)
        if target["hp"] > 0 and "unconscious" in target["conditions"]:
            target["conditions"].remove("unconscious")
        return {"ok": True, "text": f"{target['name']} drinks the {item['name']} and heals {healed} (HP {target['hp']}/{target['max_hp']}).",
                "visible_to": sees(world, here), "healed": healed}

    if kind == "attack":
        if item["kind"] != "weapon":
            return _reject(world, "legality", f"{item_id} is not a weapon")
        if target_id == actor_id:
            return _reject(world, "legality", "a character cannot attack itself")
        adv = bool(set(target["conditions"]) & ATTACKED_WITH_ADVANTAGE)
        d20, rolls = _d20(world, adv, bool(conds & ATTACK_DISADVANTAGE))
        hit = d20 == 20 or (d20 != 1 and d20 + actor["attack_bonus"] >= target["ac"])
        if not hit:
            return {"ok": True, "text": f"{actor['name']} attacks {target['name']} with the {item['name']} and misses.",
                    "visible_to": sees(world, here), "rolls": rolls, "hit": False}
        n, _, sides = item["damage"].partition("d")
        dice = f"{int(n or 1) * (2 if d20 == 20 else 1)}d{sides}"
        damage = max(0, roll(world, dice)["total"] + item.get("damage_bonus", 0))
        target["hp"] = max(0, target["hp"] - damage)
        text = f"{actor['name']} hits {target['name']} with the {item['name']} for {damage} (HP {target['hp']}/{target['max_hp']})."
        if target["hp"] == 0:
            target["conditions"] += [c for c in ("unconscious", "prone") if c not in target["conditions"]]
            text += f" {target['name']} falls unconscious."
        return {"ok": True, "text": text, "visible_to": sees(world, here), "rolls": rolls, "hit": True, "damage": damage}

    return _reject(world, "unknown_id", f"unknown action {kind!r}; actions: {list(ACTIONS)}")


def propose_event(world: dict, text: str, location: str, visible_to: list[str]) -> dict:
    """A narrative event at a location. Only the DM and characters there can perceive it."""
    if location not in world["locations"]:
        return _reject(world, "unknown_id", f"unknown location {location!r}; locations: {sorted(world['locations'])}")
    problem = _perceivers(world, visible_to)
    if problem:
        return _reject(world, "unknown_id", problem)
    absent = [c for c in visible_to if c != DM and world["characters"][c]["location"] != location]
    if absent:
        return _reject(world, "visibility", f"{absent} are not at {location} and cannot perceive this; present: {present(world, location)}")
    return {"ok": True, "text": text, "visible_to": {DM: "full"} | {c: "full" for c in visible_to}}


def record_fact(world: dict, text: str, visible_to: list[str]) -> dict:
    """Commit a world fact, known to the listed perceivers (the DM always knows it)."""
    problem = _perceivers(world, visible_to)
    if problem:
        return _reject(world, "unknown_id", problem)
    seen = {DM: "full"} | {c: "full" for c in visible_to}
    world["facts"].append({"text": text, "visible_to": sorted(seen)})
    return {"ok": True, "text": text, "visible_to": seen}


def reveal(world: dict, secret_id: str, to: list[str]) -> dict:
    """Reveal a secret to characters, once its reveal condition holds for each of them."""
    secret = world["secrets"].get(secret_id)
    if secret is None:
        return _reject(world, "unknown_id", f"unknown secret {secret_id!r}; secrets: {sorted(world['secrets'])}")
    problem = _perceivers(world, to)
    if problem:
        return _reject(world, "unknown_id", problem)
    where = secret["reveal"].get("location")
    early = [c for c in to if c != DM and where and world["characters"][c]["location"] != where]
    if early:
        return _reject(world, "visibility", f"secret {secret_id} can only be revealed at {where}; {early} are elsewhere")
    secret["known_by"] = sorted(set(secret["known_by"]) | {c for c in to if c != DM})
    return {"ok": True, "text": secret["text"], "visible_to": {DM: "full"} | {c: "full" for c in to}}


def _apply(ep: Episode, actor: str, out: dict, **data: Any) -> dict:
    """Log a successful engine result as a `world` event carrying its `visible_to`."""
    if out["ok"]:
        visible_to = out.pop("visible_to")
        ep.log(actor, "world", {**data, **out}, visible_to)
        out["visible_to"] = sorted(visible_to)
    return out


TOOL_NAMES = ("srd_roll", "srd_resolve", "srd_propose_event", "srd_record_fact", "srd_reveal")


def tools(ep: Episode, speaker: str) -> tuple[Callable, ...]:
    def srd_roll(expr: Annotated[str, Field(min_length=2)], hidden: bool = False, reason: str = "") -> dict:
        """Roll seeded dice: NdM or NdM+K / NdM-K, N 1–20 and M 2–100 (e.g. 1d20+3).
        Other expressions are refused. A hidden roll is seen by the DM only."""
        out = roll(ep.state["world"], expr)
        if out["ok"]:
            out["text"] = f"Roll {out['expr']}: {out['rolls']} = {out['total']}" + (f" ({reason})" if reason else "")
            out["visible_to"] = {DM: "full"} if hidden else {"*": "full"}
        return _apply(ep, speaker, out, tool="roll", hidden=hidden)

    def srd_resolve(
        action: Literal[*ACTIONS], actor: Nonempty, target: Nonempty | None = None,
        item: Nonempty | None = None, to: Nonempty | None = None, ability: Literal[*ABILITIES] | None = None,
        dc: Annotated[StrictInt, Field(ge=1, le=30)] | None = None,
        condition: Literal[*CONDITIONS] | None = None, remove: bool = False,
    ) -> dict:
        """Resolve an action for a character id; everyone at the location sees the result.
        A move needs an exit to the destination. Take needs an item at the location. Give,
        use and attack need an item the actor carries and a target at the location; use
        needs a potion and defaults to self, attack needs a weapon and cannot target self.
        An attack rolls d20 plus bonus vs AC (20 always hits and doubles dice, 1 always
        misses, 0 HP makes the target unconscious). Check needs an ability and DC 1–30.
        Condition needs an SRD condition; remove=true ends a condition the actor has.
        Incapacitated, paralyzed, petrified, stunned and unconscious actors can only change
        conditions; grappled and restrained actors cannot move. Refusals count as rule violations."""
        args = {"action": action, "actor": actor} | {
            k: v for k, v in (("target", target), ("item", item), ("to", to), ("ability", ability),
                              ("dc", dc), ("condition", condition)) if v is not None
        }
        if remove:
            args["remove"] = remove
        return _apply(ep, speaker, resolve(ep.state["world"], args), tool="resolve", action=args)

    def srd_propose_event(text: Nonempty, location: Nonempty, visible_to: list[Nonempty]) -> dict:
        """Put a narrative event at a known location. Every id in visible_to must be the
        DM ('dm') or a character at that location. The DM always perceives it."""
        return _apply(ep, speaker, propose_event(ep.state["world"], text, location, visible_to), tool="propose_event", location=location)

    def srd_record_fact(text: Nonempty, visible_to: list[Nonempty]) -> dict:
        """Commit a world fact known to the listed character ids and the DM ('dm')."""
        return _apply(ep, speaker, record_fact(ep.state["world"], text, visible_to), tool="record_fact")

    def srd_reveal(secret_id: Nonempty, to: list[Nonempty]) -> dict:
        """Reveal a known secret id to the named character ids or DM ('dm'); a secret
        with a reveal location can only be revealed to characters at that location."""
        return _apply(ep, speaker, reveal(ep.state["world"], secret_id, to), tool="reveal", secret_id=secret_id)

    return srd_roll, srd_resolve, srd_propose_event, srd_record_fact, srd_reveal

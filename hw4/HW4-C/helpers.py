import re
import json
import hashlib
from typing import Union


def obs_with_inventory(obs: str, inv: str) -> str:
    """
    Add the inventory to the world observation text.

    This function combines the observation text with the inventory
    to provide a more complete text observation.

    Args:
        obs (str): The observation text.
        inv (str): The inventory text.

    Returns:
        str: The combined observation and inventory text.
    """
    return obs + "\n" + inv


def parse_inventory(obs: str) -> str:
    """
    Pull the inventory items out of the observation text that includes
    the inventory (from obs_with_inventory()).

    This function searches for the inventory in the observation
    and returns the items if they are not empty.

    Args:
        obs (str): The observation text containing inventory information.

    Returns:
        str: The inventory items or 'empty' if there are no items.
    """
    m = re.search(r"Inventory[a-zA-Z0-9 \(\)]*:\s*([a-zA-Z0-9 \.\n]+)", obs)
    if m is not None:
        if "empty" not in m.group(1):
            return m.group(1).replace("\n", "")
    return "empty"


def obs_location(obs: str) -> str:
    """
    Pull the location out of the observation text.

    This function extracts the location from the first sentence
    of the observation text.

    Args:
        obs (str): The observation text.

    Returns:
        str: The location extracted from the observation.
    """
    first_sentence = obs.split(".")[0].split(" ")
    start = first_sentence.index("the") + 1
    return " ".join(first_sentence[start:])


def hash_state(state: dict) -> str:
    """
    Produces an identifier for a state dictionary.

    This function generates a hash for the given state dictionary,
    which is not guaranteed to be unique but should suffice for
    identifying the state. The hash is deterministic, so the same
    state gets the same identifier across Python processes.

    Args:
        state (dict): The state dictionary to hash.

    Returns:
        str: The string representation of the hash.
    """
    return hashlib.md5(json.dumps(state, sort_keys=True).encode("utf-8")).hexdigest()


def make_state(infos: dict) -> tuple[str, list[str]]:
    """
    Build a state identifier and the list of valid actions from the
    `infos` dict returned by `env.reset()` or `env.step()`.

    The state is built from the room description (`infos["look"]`) and
    the inventory (`infos["inventory"]`), not from the observation text,
    because some observations (e.g. "You can't move that way.") do not
    say which room the agent is in.

    Args:
        infos (dict): The infos dict returned by env.reset() / env.step().

    Returns:
        tuple[str, list[str]]: The state identifier, and the valid actions
        in that state (sorted, so the order is the same every visit).
    """
    look = infos["look"]
    state = {
        "location": obs_location(look),
        "room": look,
        "inventory": parse_inventory(obs_with_inventory(look, infos["inventory"])),
    }
    return hash_state(state), sorted(infos["validActions"])


def parse_things(obs: str) -> list[Union[str, list[str]]]:
    """
    Parse the objects out of an observation.

    This function extracts various objects mentioned in the observation
    text and returns them as a list.

    Args:
        obs (str): The observation text.

    Returns:
        list[Union[str, list[str]]]: A list of objects found in the observation.
    """
    things1 = re.findall(
        r"[yY]ou \w*\s*see [aA]? ([a-zA-Z0-9\- ]+)\,? that ([a-zA-Z0-9\-, ]+).", obs
    )
    things2 = re.findall(
        r"[tT]here is \w*\s*([a-zA-Z0-9\- ]+)\,? that ([a-zA-Z0-9\-, ]+).", obs
    )
    things3 = re.findall(r"[tT]here is \w*\s*([a-zA-Z0-9\- ]+)\.", obs)
    things3 = list(filter(lambda s: "that" not in s, things3))
    things4 = re.findall(r"[yY]ou \w*\s*see a ([a-zA-Z0-9\- ]+)\.", obs)
    things4 = list(filter(lambda s: "door" not in s and "that" not in s, things4))
    return list(
        map(
            lambda x: list(x) if type(x) is tuple else x,
            things1 + things2 + things3 + things4,
        )
    )


def parse_doors(obs: str, location: str) -> list[tuple[str, str]]:
    """
    Parse doors out of an observation.

    This function identifies open and closed doors mentioned in the
    observation text and returns them along with their status.

    Args:
        obs (str): The observation text.
        location (str): The current location of the observer.

    Returns:
        list[tuple[str, str]]: A list of tuples containing door descriptions and their statuses.
    """
    sentences = obs.split(".")
    doors = []
    dirs = re.compile("west|east|south|north")
    for sentence in sentences:
        m_open = re.search(r"open ([a-z\- ]*door)", sentence)
        m_closed = re.search(r"closed ([a-z\- ]*door)", sentence)
        dir = dirs.search(sentence.lower())
        if dir is not None:
            if m_open is not None:
                doors.append((m_open[1] + " (" + location + ") " + dir[0], "open"))
            elif m_closed is not None:
                doors.append((m_closed[1] + " (" + location + ") " + dir[0], "closed"))
    return doors


def parse_room(obs: str) -> dict[str, list[Union[str, list[str]]]]:
    """
    Parse room information from an observation.

    This function extracts and sorts the objects found in the room
    from the observation text.

    Args:
        obs (str): The observation text for the room.

    Returns:
        dict[str, list[Union[str, list[str]]]]: A dictionary containing the things in the room.
    """
    things = sorted(parse_things(obs), key=lambda x: x[0] if type(x) is list else x)
    return {"things": things}




from textworld_express import TextWorldExpressEnv
import copy
import numpy as np
import random
import re


class GhostTextWorldExpressEnv(TextWorldExpressEnv):

    def __init__(self, serverPath=None, envStepLimit=100):
        # Call the super constructor
        super().__init__(serverPath, envStepLimit)
        self.__ghost = None  # Ghost location (x, y) initially none
        self.__player = (0, 0)  # player location (x, y)
        self.__max_dist = 5  # Range the ghost is allowed to be in. Default is 5
        self.__noise_values = (
            None  # keep track of the +/- actual distance values, relative to the ghost
        )
        self.__noise_counts = (
            None  # Probability (non-normalized) of noise values, relative to the ghost
        )

    ### Override for the environment load function
    def load(self, gameName, gameParams):
        # Call the super method
        super().load(gameName, gameParams)
        # Figure out how many locations are in the gameParams. This will set max_dist
        m = re.search(r"numLocations\=([0-9]+)", gameParams)
        if m is not None and m.lastindex >= 1:
            # numLocations found in gameParams
            self.__max_dist = int(m[1]) + (1 if int(m[1]) % 2 == 0 else 0)
        else:
            # Relying on defaults
            self.__max_dist = 5
        # Initialize noise values and noise counts
        self.__noise_values = np.array(
            [i - self.__max_dist for i in range((self.__max_dist * 2) + 1)]
        )
        self.__noise_counts = np.array(
            list(
                map(
                    lambda x: int(x),
                    [2 ** (self.__max_dist - abs(v)) for v in self.__noise_values],
                )
            )
        )
        self.__ghost = None
        self.__player = (0, 0)

    ### Override for the environment reset function
    def reset(
        self,
        seed=None,
        gameFold=None,
        gameName=None,
        gameParams=None,
        generateGoldPath=False,
    ):
        # Call the super method
        obs, infos = super().reset(
            seed, gameFold, gameName, gameParams, generateGoldPath
        )
        # Randomly choose the ghost's location
        while self.__ghost is None or self.__ghost == (0, 0):
            self.__ghost = (
                random.choice(
                    list(map(lambda x: -1 * x, list(range(1, self.__max_dist + 1))))
                    + list(range(self.__max_dist + 1))
                ),
                random.choice(
                    list(map(lambda x: -1 * x, list(range(1, self.__max_dist + 1))))
                    + list(range(self.__max_dist + 1))
                ),
            )
        # reset the player
        self.__player = (0, 0)
        # Compute noisy distance to ghost
        dist = abs(self.__player[0] - self.__ghost[0]) + abs(
            self.__ghost[1] - self.__player[1]
        )  # Manhattan distance
        noisy_distance = int(
            max(
                0,
                dist
                + np.random.choice(
                    self.__noise_values,
                    p=self.__noise_counts / self.__noise_counts.sum(),
                ),
            )
        )
        noisy_distance = min(4 * self.__max_dist, noisy_distance)

        x_dist = abs(0 - self.__ghost[0])  # X distance
        noisy_distance_x = int(
            max(
                0,
                x_dist
                + np.random.choice(
                    self.__noise_values,
                    p=self.__noise_counts / self.__noise_counts.sum(),
                ),
            )
        )
        noisy_distance_x = min(4 * self.__max_dist, noisy_distance_x)

        # Make distribution
        infos["distribution"] = self.__make_distribution(noisy_distance)
        infos["x_dist_distribution"] = self.__make_distribution(noisy_distance_x)

        # Add noisy ghost distance to infos
        infos["ghost"] = noisy_distance
        # Add player location to infos
        infos["player"] = self.__player
        # add the 'report' action to the valid actions
        infos["validActions"] = infos["validActions"]
        # Add distance info to observation
        if obs == infos["look"]:
            infos["look"] = self.__make_ghost_obs(infos["look"], noisy_distance)
            infos["observation"] = infos["look"]
            obs = infos["look"]
        else:
            infos["look"] = self.__make_ghost_obs(infos["look"], noisy_distance)
        print("self.__ghost: ", self.__ghost)
        return obs, infos

    def get_max_dist(self):
        return self.__max_dist

    def step(self, action: str):
        # If ghost location is none, then the player cannot perform any actions
        # Check to see if the action is a 'report'
        if action[0:6] == "report":
            # Player is reporting
            words = action.strip().split()
            if len(words) >= 3:
                x = int(words[1])  # x position being guessed
                y = int(words[2])  # y position being guessed
                if (x, y) == self.__ghost:
                    # Guess is correct, report True and terminate game
                    self.__ghost = None
                    return "True", 1.0, True, {}
                else:
                    # Guess is incorrect, report False and terminate game
                    self.__ghost = None
                    return "False", -1.0, True, {}
        # ASSERT: not reporting (or report is ill-formatted)
        if self.__ghost is not None:
            # Call the super method
            observation, reward, isCompleted, infos = super().step(action)
            if observation == infos["look"]:
                # when the observation is the same as infos[look], it is because of a location change
                # Change player location (if at all)
                self.__player = self.__change_coordinates(self.__player, action)
            # Compute true distance and noisy distance
            dist = abs(self.__player[0] - self.__ghost[0]) + abs(
                self.__ghost[1] - self.__player[1]
            )  # Manhattan distance
            noisy_distance = int(
                max(
                    0,
                    dist
                    + np.random.choice(
                        self.__noise_values,
                        p=self.__noise_counts / self.__noise_counts.sum(),
                    ),
                )
            )
            noisy_distance = min(4 * self.__max_dist, noisy_distance)

            x_dist = abs(0 - self.__ghost[0])  # X distance
            noisy_distance_x = int(
                max(
                    0,
                    x_dist
                    + np.random.choice(
                        self.__noise_values,
                        p=self.__noise_counts / self.__noise_counts.sum(),
                    ),
                )
            )
            noisy_distance_x = min(4 * self.__max_dist, noisy_distance_x)

            # Make distribution
            infos["distribution"] = self.__make_distribution(noisy_distance)
            infos["x_dist_distribution"] = self.__make_distribution(noisy_distance_x)
            # Add noisy distance to ghost to infos
            infos["ghost"] = noisy_distance
            # Add player location to infos
            infos["player"] = self.__player
            # Add 'report' to valid actions
            infos["validActions"] = infos["validActions"]
            infos["observation"] = infos["look"]
            if observation == infos["look"]:
                # when the observation is the same as infos[look], it is because of a location change
                infos["look"] = self.__make_ghost_obs(infos["look"], noisy_distance)
                observation = infos["look"]
            else:
                infos["look"] = self.__make_ghost_obs(infos["look"], noisy_distance)
            # Return all the information
            return observation, reward, isCompleted, infos
        # ASSERT: ghost is not active, don't allow any action to be executed
        return "The game has ended.", 0.0, True, {}

    ### Make a distribution to share with agent
    def __make_distribution(self, noisy_distance):
        distribution = np.zeros(4 * self.__max_dist + 1)
        probs = self.__noise_counts / self.__noise_counts.sum()
        shifted = probs[
            max(0, self.__max_dist - noisy_distance) : min(
                len(probs), 5 * self.__max_dist - noisy_distance + 1
            )
        ]
        distribution[
            max(0, noisy_distance - self.__max_dist) : len(shifted)
            + max(0, noisy_distance - self.__max_dist)
        ] = shifted
        return distribution

    ### Make text about ghost distance to add to observation
    def __make_ghost_obs(self, obs, distance):
        return obs + "\nYou hear a ghost " + format(distance, ".2f") + " rooms away."

    ### Helper function to figure out how player's location changes
    def __change_coordinates(self, coordinates, action):
        if "move" in action:
            dir = action.split()[1]
            if dir == "north":
                return (coordinates[0], coordinates[1] + 1)
            elif dir == "south":
                return (coordinates[0], coordinates[1] - 1)
            elif dir == "east":
                return (coordinates[0] + 1, coordinates[1])
            elif dir == "west":
                return (coordinates[0] - 1, coordinates[1])
        return coordinates


# Item types that can appear as evidence, and the creatures that can leave them behind.
# Every creature can leave every item (matches bayesnet.png's fully-connected creature->item
# edges); what differs is how likely each creature is to leave each one.
ITEM_NAMES = ("coin", "knife", "book", "spoon", "shoes")
CREATURE_NAMES = ("gremlin", "goblin", "orc", "invisible_hobbit")

# Default conditional probability tables for the Hell/Middle-Earth -> creature -> item Bayes net
# (see bayesnet.png). Structure:
#   hell_prior, middle_earth_prior: P(Hell=open), P(MiddleEarth=open) -- independent root priors.
#   creature_cpt[creature]: P(creature=present | parents). Gremlin's and Invisible Hobbit's only
#     parent is, respectively, Hell and Middle-Earth, so each is keyed by a single bool. Goblin/Orc
#     have both Hell and MiddleEarth as parents, keyed by (hell, middle_earth) bool pairs.
#   item_cpt[creature][item]: {True: P(item=present | creature present), False: P(item=present |
#     creature absent)}. A creature that isn't actually in the house this episode still uses its
#     False row -- that's what accounts for items occurring naturally/incidentally, rather than
#     needing a separate background-rate mechanism. Item placement is per room: in every room,
#     independently, each of the 4 creatures rolls its own item_cpt Bernoulli for that item, and the
#     item is present in that room if *any* of those 4 rolls succeeds (a per-room Noisy-OR
#     combination). Rooms are i.i.d. given which creatures/portals are active -- there's no shared
#     "total instances in the house" pool being scattered around.
# Each creature has a two-item "signature" (knife/spoon for gremlin, knife/coin for orc, coin/shoes
# for goblin, spoon/book for invisible hobbit) it's much more likely to leave than the rest, so
# every creature is distinguishable from every other one via at least one item. Invisible Hobbit's
# "shoes" row is intentionally flat (no signal either way) -- hobbits famously go barefoot.
DEFAULT_CPTS = {
    "hell_prior": 0.30,
    "middle_earth_prior": 0.30,
    "creature_cpt": {
        "gremlin": {True: 0.60, False: 0.05},
        "goblin": {
            (True, True): 0.70, (True, False): 0.50,
            (False, True): 0.40, (False, False): 0.03,
        },
        "orc": {
            (True, True): 0.75, (True, False): 0.45,
            (False, True): 0.50, (False, False): 0.03,
        },
        "invisible_hobbit": {True: 0.60, False: 0.05},
    },
    "item_cpt": {
        "gremlin": {
            "knife": {True: 0.55, False: 0.05}, "spoon": {True: 0.55, False: 0.05},
            "coin": {True: 0.10, False: 0.04}, "shoes": {True: 0.10, False: 0.04},
            "book": {True: 0.08, False: 0.04},
        },
        "orc": {
            "knife": {True: 0.55, False: 0.05}, "coin": {True: 0.55, False: 0.05},
            "spoon": {True: 0.10, False: 0.04}, "shoes": {True: 0.10, False: 0.04},
            "book": {True: 0.08, False: 0.04},
        },
        "goblin": {
            "coin": {True: 0.55, False: 0.05}, "shoes": {True: 0.55, False: 0.05},
            "knife": {True: 0.10, False: 0.04}, "spoon": {True: 0.10, False: 0.04},
            "book": {True: 0.08, False: 0.04},
        },
        "invisible_hobbit": {
            "spoon": {True: 0.55, False: 0.05}, "book": {True: 0.55, False: 0.05},
            "knife": {True: 0.10, False: 0.04}, "coin": {True: 0.10, False: 0.04},
            "shoes": {True: 0.04, False: 0.04},
        },
    },
}


class CreatureTextWorldExpressEnv(TextWorldExpressEnv):
    """
    A TextWorldExpressEnv wrapping the 'coin' game purely for its room graph and movement
    actions. Hell/Middle-Earth portals, creature presence, and item placement are an entirely
    Python-side Bayes net (see DEFAULT_CPTS) layered on top: the underlying engine's own
    room/coin/furniture objects are never shown to the student. Every room's observation text is
    replaced with the room's real name, our own item evidence (never the real engine's objects),
    and the real direction lines (both extracted from the plain infos['look'] string the base
    engine already returns). Room *identity* -- have we been here before? -- is determined purely
    from the room's name (unique per room within a single game instance, since CoinGame never
    generates two rooms of the same type), not by tracking the player's position ourselves.

    infos['cpts'] exposes the conditional probability tables (never the sampled ground truth --
    which creatures/portals are actually active stays hidden, since inferring that is the point).
    """

    def __init__(self, serverPath=None, envStepLimit=100, cpts=None):
        super().__init__(serverPath, envStepLimit)
        self.__cpts = copy.deepcopy(cpts) if cpts is not None else copy.deepcopy(DEFAULT_CPTS)
        self.__num_locations = 8
        self.__room_index = {}  # room name -> room index, assigned in discovery order
        self.__room_items = {}  # room index -> list of item names present in that room
        self.__item_room_assignment = {}  # room index -> list of item names (pre-sampled at reset)
        self.__next_room_index = 0
        self.__ground_truth = {}  # hell/middle_earth/gremlin/goblin/orc -> bool; see get_ground_truth()

    ### Override for the environment load function
    def load(self, gameName, gameParams):
        super().load(gameName, gameParams)
        # Figure out how many locations are in the gameParams, same trick GhostTextWorldExpressEnv
        # uses -- we need this to know how many distinct rooms we can scatter items across.
        m = re.search(r"numLocations=([0-9]+)", gameParams or "")
        self.__num_locations = int(m[1]) if m is not None else 8

    ### Override for the environment reset function
    def reset(
        self,
        seed=None,
        gameFold=None,
        gameName=None,
        gameParams=None,
        generateGoldPath=False,
    ):
        obs, infos = super().reset(
            seed, gameFold, gameName, gameParams, generateGoldPath
        )

        self.__room_index = {}
        self.__room_items = {}
        self.__next_room_index = 0
        # self.seed (set by the base class's reset(), above) is the effective seed for this
        # episode -- None if the caller never gave one, in which case room layout itself is also
        # randomized. Sampling from a local random.Random(self.seed) instance (not the global
        # random module) makes reset(seed=X) fully reproducible, including which creatures/
        # portals/items got sampled, not just the room layout.
        self.__sample_world(random.Random(self.seed) if self.seed is not None else random)

        obs = self.__enter_room(infos["look"])
        infos["observation"] = obs
        infos["look"] = obs
        infos["cpts"] = self.__cpts
        infos["validActions"] = self.__filter_valid_actions(infos["validActions"])
        return obs, infos

    def step(self, action: str):
        observation, reward, isCompleted, infos = super().step(action)
        if observation == infos["look"]:
            # Either a successful move, or a self-loop "look around" -- in both cases infos['look']
            # reflects wherever the player currently is, so (re)compute our custom room text for it.
            observation = self.__enter_room(infos["look"])
            infos["observation"] = observation
            infos["look"] = observation
        infos["cpts"] = self.__cpts
        infos["validActions"] = self.__filter_valid_actions(infos["validActions"])
        return observation, reward, isCompleted, infos

    def get_cpts(self):
        return self.__cpts

    ### FOR GRADING/INSTRUCTOR USE ONLY. Returns which portals/creatures were actually sampled
    ### this episode (hell/middle_earth/gremlin/goblin/orc/invisible_hobbit -> bool) -- exactly
    ### what a solution's run_agent() is supposed to infer. Students must never call this from
    ### their own solution;
    ### an autograder should treat any use of it there the same as reading other private ENV state
    ### (a 0), since it trivially reveals the answer. Intended usage is from grading code, e.g.:
    ###   env.reset(seed=seed, ...)
    ###   truth = env.get_ground_truth()
    ###   probabilities = run_agent(env, obs, infos)
    ###   correct = (probabilities["orc"] > 0.5) == truth["orc"]
    def get_ground_truth(self) -> dict:
        return dict(self.__ground_truth)

    ### Sample which portals/creatures are active this episode (recorded into __ground_truth for
    ### grading -- see get_ground_truth() -- but never exposed via infos) and, for every room in
    ### the house, which items are present in it. See DEFAULT_CPTS's docstring for the generative
    ### model. `rng` is either the global random module (unseeded episode) or a random.Random(seed)
    ### instance (reproducible episode) -- both expose the same .random() API, so the code below
    ### doesn't care which one it got.
    def __sample_world(self, rng):
        hell = rng.random() < self.__cpts["hell_prior"]
        middle_earth = rng.random() < self.__cpts["middle_earth_prior"]

        creature_cpt = self.__cpts["creature_cpt"]
        active = {
            "gremlin": rng.random() < creature_cpt["gremlin"][hell],
            "goblin": rng.random() < creature_cpt["goblin"][(hell, middle_earth)],
            "orc": rng.random() < creature_cpt["orc"][(hell, middle_earth)],
            "invisible_hobbit": rng.random() < creature_cpt["invisible_hobbit"][middle_earth],
        }
        self.__ground_truth = {
            "hell": hell, "middle_earth": middle_earth,
            "gremlin": active["gremlin"], "goblin": active["goblin"], "orc": active["orc"],
            "invisible_hobbit": active["invisible_hobbit"],
        }

        # Each room, independently, gets an item if any of the 4 creatures' independent per-room
        # rolls for that item succeeds (Noisy-OR). Rooms are i.i.d. given `active` -- no shared
        # "total instances in the house" pool, unlike a scatter-a-fixed-count-into-rooms model.
        item_cpt = self.__cpts["item_cpt"]
        self.__item_room_assignment = {}
        for room_idx in range(self.__num_locations):
            room_items = []
            for item in ITEM_NAMES:
                present = any(
                    rng.random() < item_cpt[creature][item][active[creature]]
                    for creature in CREATURE_NAMES
                )
                if present:
                    room_items.append(item)
            self.__item_room_assignment[room_idx] = room_items

    ### Assigns the current room a room index the first time its name is seen (in discovery order)
    ### and looks up its pre-sampled item contents; on a revisit (same room name), returns the same
    ### contents as before. Builds the observation text students actually see: the real room name
    ### and real direction lines (parsed out of the engine's own look text), plus our own
    ### item-evidence line.
    def __enter_room(self, real_look):
        # Room.getDescription() (Scala side) always separates the object list from the direction
        # lines with exactly one "\n" -- we keep the direction lines, drop the (irrelevant) object
        # list, and pull the room name back out of it via regex. Room names are unique within a
        # single game instance (CoinGame never generates two rooms of the same type), so the name
        # alone is enough to recognize "have I been here before?" -- no need to track position.
        parts = real_look.split("\n")
        m = re.match(r"You are in the ([^.]+)\.", parts[0])
        room_name = m[1] if m is not None else "room"
        direction_text = parts[1] if len(parts) > 1 else ""

        if room_name not in self.__room_index:
            idx = self.__next_room_index
            self.__room_index[room_name] = idx
            self.__room_items[idx] = self.__item_room_assignment.get(idx, [])
            self.__next_room_index += 1
        items = self.__room_items[self.__room_index[room_name]]

        items_line = "Items in this room: " + (", ".join(items) if items else "none") + "."
        return f"You are in the {room_name}.\n{items_line}\n{direction_text}"

    ### This assignment is observe-only (no picking up/carrying items), so hide the real engine's
    ### take/inventory actions -- they only ever refer to CoinGame's real (irrelevant) coin object,
    ### never to our own item evidence, and would otherwise be a confusing red herring.
    def __filter_valid_actions(self, validActions):
        return [a for a in validActions if a.startswith("move ") or a == "look around"]

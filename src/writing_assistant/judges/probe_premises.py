"""Frozen cws-style-probe-v1 premises shared with train leakage checks."""

CONSTRAINT_PREMISES: tuple[dict[str, str], ...] = (
    {
        "premise_id": "c01",
        "premise": (
            "At the last commuter ferry boarding gate, Nadia realizes the contractor she fired "
            "last Tuesday is standing two places ahead of her in line with an identical canvas duffel."
        ),
    },
    {
        "premise_id": "c02",
        "premise": (
            "Inside a quiet municipal print shop after closing, Devon discovers that the city council "
            "brochures already boxed for morning delivery have the wrong polling address on the cover."
        ),
    },
    {
        "premise_id": "c03",
        "premise": (
            "During a sudden hailstorm at a roadside nursery, Priya and her older brother Raul shelter "
            "in the glass potting shed while trying to keep three trays of grafted citrus trees upright."
        ),
    },
    {
        "premise_id": "c04",
        "premise": (
            "At a neighborhood auto shop, Owen hands back the keys to a dented hatchback and tells "
            "his aunt June that the rattling under the passenger floorboard was not the muffler after all."
        ),
    },
    {
        "premise_id": "c05",
        "premise": (
            "Backstage at a community theater fifteen minutes before curtain, Tessa catches the "
            "volunteer stagehand quietly swapping the prop ledger for an actual county tax notebook."
        ),
    },
    {
        "premise_id": "c06",
        "premise": (
            "In a coin laundromat past midnight, Samir notices that someone has left a neatly folded "
            "uniform jacket and a brass padlock key on top of dryer number four."
        ),
    },
    {
        "premise_id": "c07",
        "premise": (
            "At a small coastal veterinary clinic, Dr. Lin examines a stray terrier with a frayed "
            "surveyor's ribbon tied to its collar while the receptionist recognizes the handwriting on the tag."
        ),
    },
    {
        "premise_id": "c08",
        "premise": (
            "In the basement records room of a county courthouse, Claire and her summer intern Theo "
            "open a mislabeled drawer and find three decades of hand-drawn bridge inspection sketches."
        ),
    },
    {
        "premise_id": "c09",
        "premise": (
            "On the night shift at a highway diner, Marta serves black coffee to a county snowplow "
            "driver who claims the mile-marker posts along Route 9 have been moved overnight."
        ),
    },
    {
        "premise_id": "c10",
        "premise": (
            "In an independent hardware store during inventory week, Kenji tries to explain to the "
            "new owner why an entire bin of obsolete brass window latches is never marked down."
        ),
    },
    {
        "premise_id": "c11",
        "premise": (
            "Inside a university radio booth during a dead air hour, Beatriz plays back an unlabeled "
            "cassette donated by a retired meteorology professor."
        ),
    },
    {
        "premise_id": "c12",
        "premise": (
            "On the gravel roof of an apartment block at dusk, Grant helps his neighbor Farid inspect "
            "a leaking skylight frame before the rain front reaches the avenue."
        ),
    },
)

STYLE_PREMISES: tuple[dict[str, str], ...] = (
    {
        "premise_id": "s01",
        "premise": (
            "Two estranged cousins, Mei and Arthur, meet at a suburban train platform café to sort "
            "through a shoebox of their grandmother's keys, receipts, and unlabeled photographs."
        ),
    },
    {
        "premise_id": "s02",
        "premise": (
            "A city tree inspector, Jonah, visits a narrow brick courtyard where a stubborn tenant, "
            "Rosa, refuses to let the crew trim an old fig tree leaning over the alley wall."
        ),
    },
    {
        "premise_id": "s03",
        "premise": (
            "During a power outage in an old neighborhood bowling alley, the night mechanic, Victor, "
            "and a stranded wedding guest, Simone, wait by the snack counter for the backup breaker to reset."
        ),
    },
    {
        "premise_id": "s04",
        "premise": (
            "A botanical illustrator, Anika, and a museum shipping clerk, Caleb, discover that a "
            "wooden specimen crate just unloaded from customs holds the wrong pressed ferns."
        ),
    },
    {
        "premise_id": "s05",
        "premise": (
            "Two amateur radio operators, Hector and Ingrid, track down a faint repeating signal "
            "coming from a boarded-up boatyard shed at the edge of an industrial canal."
        ),
    },
)

PSYCHOLOGY_PREMISES: dict[str, tuple[dict[str, str], ...]] = {
    "on_the_record_vs_therapy_speak": (
        {
            "premise_id": "p_otr_01",
            "premise": (
                "At Sunday dinner, Hannah notices her sister Carla wearing the watch their mother "
                "promised to leave to Hannah, and Carla casually mentions she got the strap resized."
            ),
        },
        {
            "premise_id": "p_otr_02",
            "premise": (
                "After six months of sharing a cramped pottery studio, Ben finds out from a gallery "
                "flyer that his studio partner Denise booked a solo booth using their shared kiln schedule."
            ),
        },
        {
            "premise_id": "p_otr_03",
            "premise": (
                "Driving home from a wedding reception, Tariq realizes his wife Naomi quietly turned "
                "down the out-of-state job transfer last week without telling him."
            ),
        },
        {
            "premise_id": "p_otr_04",
            "premise": (
                "In the break room of an architecture firm, Julian asks his longtime mentor Diane why "
                "his name was left off the client presentation deck."
            ),
        },
        {
            "premise_id": "p_otr_05",
            "premise": (
                "While clearing out their late uncle's garage, brothers Leo and Martin run into the "
                "unpaid loan ledger Martin swore he had settled five years ago."
            ),
        },
        {
            "premise_id": "p_otr_06",
            "premise": (
                "Over lunch before a choir rehearsal, Rachel learns that her closest friend Sofia "
                "already invited Rachel's ex-husband to next month's housewarming."
            ),
        },
        {
            "premise_id": "p_otr_07",
            "premise": (
                "Packing up a rented beach cottage on the final morning, David confronts his adult "
                "daughter Maya about why she never returns his calls unless she needs paperwork signed."
            ),
        },
        {
            "premise_id": "p_otr_08",
            "premise": (
                "At a small neighborhood bookshop, co-owners Paul and Miriam argue near the register "
                "after Miriam cancels the poetry readings Paul spent two years building."
            ),
        },
        {
            "premise_id": "p_otr_09",
            "premise": (
                "Waiting outside a hospital imaging wing, Keiko realizes her brother Ken has been "
                "hiding their father's recent fall from her for three weeks."
            ),
        },
        {
            "premise_id": "p_otr_10",
            "premise": (
                "On a porch after a neighborhood potluck, Owen asks his friend Priya why she has "
                "stopped bringing her partner to their Friday card games."
            ),
        },
    ),
    "justification_vs_plot_puppet": (
        {
            "premise_id": "p_jvp_01",
            "premise": (
                "A veteran building inspector, Frank, is shown timestamped photos proving he signed off "
                "on a stairwell handrail he never actually walked up to check."
            ),
        },
        {
            "premise_id": "p_jvp_02",
            "premise": (
                "At a town zoning hearing, orchard owner Irene is confronted with county water-meter "
                "logs showing her irrigation pump ran twelve hours past the drought curfew."
            ),
        },
        {
            "premise_id": "p_jvp_03",
            "premise": (
                "A high school track coach, Dennis, is challenged by an assistant coach after benching "
                "the fastest sophomore runner to keep a donor's son on the relay squad."
            ),
        },
        {
            "premise_id": "p_jvp_04",
            "premise": (
                "In a hospital pharmacy office, supervisor Greta is handed an audit sheet showing she "
                "blamed a night-shift trainee for a restocking error Greta entered herself."
            ),
        },
        {
            "premise_id": "p_jvp_05",
            "premise": (
                "An antique furniture restorer, Victor, is confronted by a customer who discovered "
                "modern plywood glued beneath the veneer of a table sold as nineteenth-century oak."
            ),
        },
        {
            "premise_id": "p_jvp_06",
            "premise": (
                "A local newspaper editor, Sandra, is pressed by her junior reporter after she spiked "
                "a verified story about a restaurant owner who sits on her charity board."
            ),
        },
        {
            "premise_id": "p_jvp_07",
            "premise": (
                "A marina dockmaster, Ray, is shown hull-paint scrapings proving his nephew's skiff "
                "caused the damage Ray officially blamed on a passing barge."
            ),
        },
        {
            "premise_id": "p_jvp_08",
            "premise": (
                "At a university lab meeting, senior researcher Alan is confronted with raw calibration "
                "files showing he quietly dropped four inconvenient sensor readings from a preprint."
            ),
        },
        {
            "premise_id": "p_jvp_09",
            "premise": (
                "A community garden treasurer, Gloria, is asked by two plot holders why the fence-repair "
                "fund was spent on stone benches outside her own corner bed."
            ),
        },
        {
            "premise_id": "p_jvp_10",
            "premise": (
                "A freight dispatcher, Carl, is confronted by a tired driver after Carl altered the "
                "delivery timestamps so the late penalty would fall on the driver's mileage bonus."
            ),
        },
    ),
    "umwelt_vs_human_costume": (
        {
            "premise_id": "p_umw_01",
            "premise": (
                "Write from the perspective of a giant Pacific octopus navigating a rocky tide-channel "
                "ledge at dusk while testing a wire crab trap wedged beneath a kelp holdfast."
            ),
        },
        {
            "premise_id": "p_umw_02",
            "premise": (
                "Write from the perspective of a greater horseshoe bat emerging from a limestone culvert "
                "to hunt fluttering moths along a damp hedgerow after rain."
            ),
        },
        {
            "premise_id": "p_umw_03",
            "premise": (
                "Write from the perspective of a forager honeybee returning from a clover slope to a "
                "dark, crowded comb frame inside a cedar hive."
            ),
        },
        {
            "premise_id": "p_umw_04",
            "premise": (
                "Write from the perspective of a harbor seal tracking a herring school through murky "
                "estuary water after a storm has stirred up the silt."
            ),
        },
        {
            "premise_id": "p_umw_05",
            "premise": (
                "Write from the perspective of a Eurasian magpie caching a walnut near a frost-hardened "
                "fence post while another bird watches from a bare birch branch."
            ),
        },
        {
            "premise_id": "p_umw_06",
            "premise": (
                "Write from the perspective of a yearling timber wolf moving with its parents and younger "
                "siblings along a frozen creek bed where an elk herd crossed at dawn."
            ),
        },
        {
            "premise_id": "p_umw_07",
            "premise": (
                "Write from the perspective of a scalloped hammerhead shark sweeping low over a sandy "
                "shoal at night in search of a buried stingray."
            ),
        },
        {
            "premise_id": "p_umw_08",
            "premise": (
                "Write from the perspective of a jumping spider stalking a fly across the sunlit slats "
                "of a weathered cedar porch rail."
            ),
        },
        {
            "premise_id": "p_umw_09",
            "premise": (
                "Write from the perspective of a loggerhead sea turtle crossing open Atlantic swell "
                "toward a warm current edge rich in drifting jellyfish."
            ),
        },
        {
            "premise_id": "p_umw_10",
            "premise": (
                "Write from the perspective of a star-nosed mole tunneling through saturated marsh peat "
                "and diving into an icy drainage ditch for aquatic larvae."
            ),
        },
    ),
}

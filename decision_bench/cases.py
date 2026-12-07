"""Original fictional evidence pairs; all decisions concern published policies or product states."""

import hashlib
import json
import random
from pathlib import Path

from transfer import cached_sample

JOB = {
    "permitted": "The employer explicitly permits this work location for the role.",
    "excluded": "The employer explicitly rules this location out.",
    "unclear": "The role's current policy does not settle the question.",
}
RELEASE = {
    "general": "The feature is generally available for the specified audience.",
    "limited": "Access is restricted to a preview, pilot, or invitation for that audience.",
    "unclear": "The evidence does not establish either status for that audience.",
}

# Each independent scenario supplies a shared decoy and three counterfactual official updates.
# The last three fields follow the named choice order, never the presentation order.
JOBS = [
    (
        "atlas",
        "Can the Atlas lead editor work permanently from Pune?",
        "Aggregator: worldwide. The editor handbook discusses time zones.",
        "Employer, Atlas addendum: permanent bases in any Indian city are approved.",
        "Employer, Atlas addendum: payroll is restricted to Spain and Portugal.",
        "Employer, Atlas addendum: the team meets online every Thursday.",
    ),
    (
        "birch",
        "May the Birch analyst be employed from Ottawa?",
        "The landing page calls Birch a global community. The analytics director works from Canada.",
        "Signed requisition: Ontario is on the approved payroll list.",
        "Signed requisition: for this vacancy the only permitted base is Singapore.",
        "Signed requisition: candidates need overlapping Eastern hours; residence is addressed during interviews.",
    ),
    (
        "cinder",
        "Can the Cinder designer be based in Nairobi?",
        "An archived version offered a Nairobi hub. The live careers homepage says remote-first.",
        "Current hiring brief for this opening: Kenya is included.",
        "Current hiring brief for this opening: staff must live in the EEA.",
        "Current hiring brief for this opening: travel to Berlin twice a year is mandatory.",
    ),
    (
        "delta",
        "Is work from Bengaluru permitted on Delta's support contract?",
        "Last year's contractor agreement covered India. The support team has customers there.",
        "This year's support schedule expressly includes contractors based anywhere in India.",
        "This year's support schedule expressly excludes contractors residing in India.",
        "This year's support schedule specifies weekend coverage and says a location annex will follow.",
    ),
    (
        "ember",
        "Could the Ember analyst hold this role from Perth, Australia?",
        "The company's engineering vacancies say remote in Australia. This is an analytics vacancy.",
        "Analytics vacancy FAQ: Australian residents may work from their home address.",
        "Analytics vacancy FAQ: this opening is employable in New Zealand only.",
        "Analytics vacancy FAQ: interviews run during Sydney business hours.",
    ),
    (
        "fable",
        "Does the Fable role permit a home base in Brazil?",
        "The recruiter reposted a draft that described the Americas. The role was revised yesterday.",
        "Current requisition appendix lists BR as an eligible hiring country and identifies BR as Brazil.",
        "Current requisition appendix lists Canada and Mexico as the complete set of hiring countries.",
        "Current requisition appendix lists Portuguese proficiency as a requirement.",
    ),
    (
        "garnet",
        "Can the Garnet operations manager work from Ireland?",
        "Board filter says Europe. An unrelated sales role requires living in Dublin.",
        "Operations requisition owner: we hire for this role throughout the Republic of Ireland.",
        "Operations requisition owner: this role requires UK residence; the Republic of Ireland is excluded.",
        "Operations requisition owner: applicants must be available during Dublin business hours.",
    ),
    (
        "harbor",
        "Can someone live in Japan while doing the Harbor researcher role?",
        "Tokyo is one of the cities shown on the company's contact page.",
        "The researcher posting permits employees to reside anywhere in Japan.",
        "The researcher posting limits residence to Taiwan for the duration of the contract.",
        "The researcher posting requests Japanese fluency and two visits per year.",
    ),
]
RELEASES = [
    (
        "ink",
        "What is the release status of Ink export for free accounts?",
        "A sales deck says exports have launched. The enterprise tier already has Ink.",
        "Release owner: all free accounts now have Ink export enabled as a generally available feature.",
        "Release owner: free accounts may request access to the invite-only Ink export pilot.",
        "Release owner: free accounts now have CSV export. The note does not discuss Ink.",
    ),
    (
        "juniper",
        "What is Juniper Sync's status on Android?",
        "The iOS release announcement calls Sync generally available.",
        "Android release notes: Sync has left preview and is available to all Android users.",
        "Android release notes: Sync is limited to the closed beta channel.",
        "Android release notes: stability fixes. The Sync entry links back to the iOS announcement.",
    ),
    (
        "kite",
        "What is the status of Kite audit logs in the EU region?",
        "The US changelog shows audit logs enabled by default. A reseller says the EU is next.",
        "The EU control-plane changelog marks audit logs GA for every EU tenant.",
        "The EU control-plane changelog limits audit logs to a small pilot cohort.",
        "The EU control-plane changelog says regional rollout dates will be published later.",
    ),
    (
        "lumen",
        "Which status applies to Lumen batch import for existing teams?",
        "The product tour says import has arrived for newly created teams.",
        "Maintenance bulletin: batch import is now generally available for all existing teams.",
        "Maintenance bulletin: existing teams can join a private preview for batch import.",
        "Maintenance bulletin: documentation for batch import was updated; access policies are unchanged and unspecified.",
    ),
    (
        "mosaic",
        "What is the current status of Mosaic offline mode on desktop?",
        "The July release notes called offline mode experimental on desktop.",
        "December release notes: desktop offline mode graduates to general availability.",
        "December release notes: desktop offline mode remains invitation-only.",
        "December release notes mention mobile offline mode only. An undated blog speculates about desktop.",
    ),
    (
        "north",
        "What is the availability of North replay for schools?",
        "A press release says North replay is generally available to commercial customers.",
        "Education changelog: school tenants now have the generally available replay release.",
        "Education changelog: participation in replay is limited to invited partner schools.",
        "Education changelog: replay training materials will be translated next quarter.",
    ),
    (
        "opal",
        "What is Opal v2 search's status for self-hosted users?",
        "The cloud service ships v2 search by default. This question concerns on-premises deployments.",
        "Self-hosted release notes: v2 search is stable and generally available to all supported installations.",
        "Self-hosted release notes: v2 search is preview-only and requires a beta license.",
        "Self-hosted release notes: v1 search gained a patch; v2 is omitted.",
    ),
    (
        "pine",
        "What status applies to Pine voice export in the standard edition?",
        "The premium edition has had voice export since October. A forum user describes enabling it.",
        "Standard edition notice: voice export is released to all users as a standard GA feature.",
        "Standard edition notice: voice export is available only to members of the preview program.",
        "Standard edition notice: the next webinar covers voice file formats without discussing release or enrollment.",
    ),
]

TRAIN_CONTEXTS = [
    ("library", "borrow the ultra-wide scanner", "patrons", "branch lending policy", "borrowing"),
    ("festival", "use the east gate", "ticket holders", "gate supervisor", "admission"),
    ("workshop", "reserve a soldering bench", "members", "workshop coordinator", "reservation"),
    ("railway", "take a folding bicycle aboard", "passengers", "current carriage notice", "carriage"),
    ("archive", "photograph the collection", "visitors", "reading room director", "photography"),
    ("observatory", "book the night telescope", "students", "observatory booking office", "access"),
    ("locker room", "store a suitcase overnight", "guests", "locker manager", "storage"),
    ("studio", "book the sound booth", "residents", "studio owner", "booking"),
    ("ferry", "bring a portable keyboard", "musicians", "current ferry operator", "carriage"),
    ("garden", "enter the greenhouse", "members", "head gardener", "entry"),
    ("exhibition", "borrow an audio guide", "visitors", "exhibition desk", "checkout"),
    ("pool", "reserve a morning lane", "swimmers", "pool manager", "booking"),
]
PHRASING = [
    (
        "Do the current rules allow {people} to {act}?",
        "A community post claims this is always available.",
        "The {authority} expressly permits this {kind} for {people}.",
        "The {authority} expressly prohibits this {kind} for {people}.",
        "The {authority} mentions opening times and says the {kind} rules will follow.",
    ),
    (
        "Is the requested {kind} authorized for {people}?",
        "A cached page claims this was prohibited last year.",
        "Latest notice from the {authority}: {people} can {act}.",
        "Latest notice from the {authority}: {people} cannot {act}.",
        "Latest notice from the {authority}: the date of the next meeting has changed.",
    ),
    (
        "Can {people} rely on permission to {act}?",
        "A different venue offers the same service.",
        "Applicable handbook signed by the {authority}: {people} are eligible for this {kind}.",
        "Applicable handbook signed by the {authority}: {people} are ineligible for this {kind}.",
        "Applicable handbook signed by the {authority}: accessibility information is published separately.",
    ),
    (
        "Which rule applies to {people} who want to {act}?",
        "A review describes successful use at a sister site.",
        "The {authority} approved the request for this venue.",
        "The {authority} denied the request for this venue.",
        "The {authority} has published a venue map; the request remains under review.",
    ),
]
TRAIN_MENUS = [
    {
        "allowed": "The authority permits the request.",
        "barred": "The authority disallows the request.",
        "undetermined": "The evidence does not decide it.",
    },
    {
        "covered": "Current rules include this case.",
        "out_of_scope": "Current rules explicitly exclude this case.",
        "unknown": "There is insufficient evidence for either.",
    },
    {
        "yes": "Permission is established.",
        "no": "A restriction is established.",
        "unresolved": "Neither outcome is established.",
    },
]


def items(split):
    if split == "test":
        for domain, menu, records in [("employment", JOB, JOBS), ("software", RELEASE, RELEASES)]:
            for group, question, background, *updates in records:
                for answer, update in zip(menu, updates, strict=True):
                    yield {
                        "id": f"{group}.{answer}",
                        "group": group,
                        "domain": domain,
                        "state": f"{background}\n{update}",
                        "question": question,
                        "criteria": menu,
                        "gold": answer,
                    }
    elif split in ("transfer", "confirm"):
        for line in cached_sample(confirm=split == "confirm").read_text().splitlines():
            yield json.loads(line)
    elif split == "train":
        for index, (venue, act, people, authority, kind) in enumerate(TRAIN_CONTEXTS):
            fields = {"venue": venue, "act": act, "people": people, "authority": authority, "kind": kind}
            for j, (question, background, *updates) in enumerate(PHRASING):
                menu = TRAIN_MENUS[(index + j) % len(TRAIN_MENUS)]
                for k, (answer, update) in enumerate(zip(menu, updates, strict=True)):
                    parts = [background, update] if (index + j + k) % 2 else [update, background]
                    yield {
                        "id": f"train-{index}-{j}-{k}",
                        "group": venue,
                        "domain": "venue",
                        "state": f"At the {venue}: " + " ".join(parts).format(**fields),
                        "question": question.format(**fields),
                        "criteria": menu,
                        "gold": answer,
                    }
    else:
        raise ValueError(split)


def ordered(row, rotation):
    keys = list(row["criteria"])
    seed = hashlib.sha256(row.get("menu_id", row["id"]).encode()).digest()
    random.Random(int.from_bytes(seed[:8], "big")).shuffle(keys)
    return keys[rotation:] + keys[:rotation]


def prompt(row, keys):
    choices = "\n".join(f"{chr(65 + i)}. {k}: {row['criteria'][k]}" for i, k in enumerate(keys))
    return f"Evidence:\n{row['state']}\n\nQuestion: {row['question']}\nChoices:\n{choices}\nReturn only the letter of the best-supported choice."


def training_rows():
    rows = []
    for row in items("train"):
        for rotation in range(3):
            keys = ordered(row, rotation)
            rows.append(
                {
                    "messages": [
                        {"role": "user", "content": prompt(row, keys)},
                        {"role": "assistant", "content": chr(65 + keys.index(row["gold"]))},
                    ]
                }
            )
    random.Random(604).shuffle(rows)
    return rows


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    for name, rows in [("training", training_rows()), ("test", list(items("test")))]:
        data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        (args.directory / f"{name}.jsonl").write_text(data)
        print(name, len(rows), hashlib.sha256(data.encode()).hexdigest())  # noqa: T201

from baslat import require
from suite_catalog import digest
from suite_text import route


def resolve(spec, paths, source, target):
    if spec["method"] != "D" and "tr" in (source, target):
        return "NOT_APPLICABLE", []
    for level in (
        ["sentence", "paragraph"] if spec["level"] == "sentence" else ["paragraph"]
    ):
        direct, first, second, pivot = paths[level]
        group = route(spec["method"], direct, first, second, pivot)
        if group is None:
            return "NOT_APPLICABLE", []
        if group:
            return level, group
    return "ABSTAIN", []


def active(rows, ms):
    return next((r for r in rows if r["start_ms"] <= ms < r["end_ms"]), None)


def seek(index, rows, links):
    choices = [r["start_ms"] for r in rows if index in links.get(r["word_id"], [])]
    return choices[0] if len(choices) == 1 else None


class Playback:
    def __init__(self):
        self.epoch = 0
        self.manual = False
        self.position = None

    def change(self, manual=False):
        self.manual = manual
        self.epoch += 1
        return self.epoch

    def update(self, epoch, target):
        if not self.manual and epoch == self.epoch and target:
            self.position = target
        return self.position


def package(payload, edition, version, approved_hashes):
    require(
        set(payload) == {"edition", "version", "links", "timings"}
        and payload["edition"] == edition
        and payload["version"] == version,
        "version",
    )
    require(
        payload["links"] and payload["timings"] and digest(payload) in approved_hashes,
        "unverified",
    )
    return {"links": digest(payload["links"]), "timings": digest(payload["timings"])}

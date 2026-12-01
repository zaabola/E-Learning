"""Stage 6: deterministic script-adherence indicators.

Separate rates are reported; no combined score (spec 6 / 10.A). Order change is
the share of discordant pairs among matched script ideas (Kendall-style), using
each script idea's first spoken unit. Ties (two script ideas expressed by the
same spoken unit) are not comparable and are skipped.
"""

from __future__ import annotations

from itertools import combinations

from psa.config import AdherenceConfig
from psa.schemas import (AdherenceIndicators, AdherenceLabel, IdeaUnit, MatchLabel, MatchResult,
                         Organisation, Reliability)
from psa.stages.compare import jaccard

MATCHED = {MatchLabel.EQUIVALENT, MatchLabel.PARTIAL}


def order_discordance(matches: list[MatchResult], script: list[IdeaUnit],
                      spoken: list[IdeaUnit]) -> float | None:
    spos = {u.id: u.position for u in script}
    opos = {u.id: u.position for u in spoken}
    seq = [(spos[m.script_id], min(opos[o] for o in m.spoken_ids))
           for m in matches if m.label in MATCHED and m.script_id and m.spoken_ids]
    comparable = discordant = 0
    for (s1, o1), (s2, o2) in combinations(seq, 2):
        if s1 == s2 or o1 == o2:
            continue
        comparable += 1
        discordant += (s1 - s2) * (o1 - o2) < 0
    return round(discordant / comparable, 3) if comparable else None


def compute_adherence(matches: list[MatchResult], script: list[IdeaUnit], spoken: list[IdeaUnit],
                      cfg: AdherenceConfig | None = None,
                      reliability: Reliability = Reliability.SUFFICIENT) -> AdherenceIndicators:
    cfg = cfg or AdherenceConfig()
    weights = {u.id: u.weight for u in script if u.weight > 0}
    total_w = sum(weights.values()) or 1.0
    script_matches = [m for m in matches if m.script_id in weights]
    counts = {lab.value: 0 for lab in MatchLabel}
    for m in matches:
        counts[m.label.value] += 1

    def rate(label: MatchLabel) -> float:
        return round(sum(weights[m.script_id] for m in script_matches if m.label == label) / total_w, 3)

    covered, partial = rate(MatchLabel.EQUIVALENT), rate(MatchLabel.PARTIAL)
    contra = rate(MatchLabel.CONTRADICTION)
    disc = order_discordance(matches, script, spoken)
    organisation = (Organisation.NOT_ASSESSABLE if disc is None else
                    Organisation.PRESERVED if disc <= cfg.organisation_preserved else
                    Organisation.PARTLY_CHANGED if disc <= cfg.organisation_partly else
                    Organisation.SUBSTANTIALLY_CHANGED)

    stext = {u.id: u.text for u in script}
    otext = {u.id: u.text for u in spoken}
    overlaps = [jaccard(stext[m.script_id], " ".join(otext[o] for o in m.spoken_ids))
                for m in script_matches if m.label == MatchLabel.EQUIVALENT]
    overlap = round(sum(overlaps) / len(overlaps), 3) if overlaps else None

    if reliability == Reliability.INSUFFICIENT or not weights:
        label = AdherenceLabel.INSUFFICIENT
    elif (covered >= cfg.close_covered and organisation in (Organisation.PRESERVED, Organisation.NOT_ASSESSABLE)
          and (overlap or 0) >= cfg.close_overlap):
        label = AdherenceLabel.CLOSELY_FOLLOWS
    elif covered >= cfg.paraphrase_covered and organisation != Organisation.SUBSTANTIALLY_CHANGED and contra == 0:
        label = AdherenceLabel.PARAPHRASING
    elif covered + partial >= cfg.partial_matched and organisation != Organisation.SUBSTANTIALLY_CHANGED:
        label = AdherenceLabel.PARTIAL
    else:
        label = AdherenceLabel.VARIATION

    return AdherenceIndicators(
        n_script_ideas=len(weights), n_spoken_ideas=len([u for u in spoken if u.weight > 0]),
        label_counts=counts, covered_rate=covered, partial_rate=partial,
        not_detected_rate=rate(MatchLabel.NOT_DETECTED), contradiction_rate=contra,
        uncertain_rate=rate(MatchLabel.UNCERTAIN), additional_count=counts[MatchLabel.ADDITIONAL.value],
        order_discordant_ratio=disc, organisation=organisation, mean_lexical_overlap=overlap,
        adherence_label=label, reliability=reliability,
    )

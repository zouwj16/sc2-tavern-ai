"""Ordered pool operations, handwritten from the economy rules.

Active bucket order is semantic: removal swaps in the last active entry. A
discover first consumes one full-range random integer per remaining copy,
then filters the resulting order. Neither operation uses random.shuffle.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class PoolSnapshot:
    buckets: tuple
    remaining: tuple
    candidates: tuple


class CardPool:
    COPIES = {1: 16, 2: 15, 3: 13, 4: 11, 5: 9, 6: 6, 7: 12}
    EXCLUDED_IDENTITIES = frozenset((2, 3, 4))

    def __init__(self, rules, packs, banned_cards=None, pool_copies=None):
        from .card_bans import validate_banned_cards, REMOVED_CARDS
        self.banned_cards = frozenset(validate_banned_cards(banned_cards, rules)) | REMOVED_CARDS
        packs = tuple(packs)
        if not packs or any(type(i) is not int or not 1 <= i <= 12 for i in packs):
            raise ValueError('packs must contain valid map pack indices')
        self.rules = rules
        self.packs = frozenset(packs)
        self.buckets = [[] for _ in range(24)]
        self.remaining = [0] * rules.schema['pool_size']
        self.candidates = ()
        for index, template in sorted(rules.templates.items()):
            policy = rules.packs[str(template.pack)]['pool_policy']
            copies = self.COPIES.get(template.tier, 0)
            if policy['lv_是否固定卡池数量']:
                copies = policy['lv_固定卡池数量']
            else:
                copies = int(copies * policy['lv_卡池比例'])
            copies = (pool_copies or {}).get(index, copies)
            if template.pack in self.packs:
                for _ in range(copies):
                    self.return_card(index)

    def return_card(self, template_id):
        # Returns deliberately do not test enabled packs: effects can generate
        # a valid card from a currently disabled pack and later sell it.
        if template_id <= 0 or template_id in self.banned_cards:
            return
        card = self.rules.templates[template_id]
        bucket = 4 * (card.tier - 1) + card.race
        if card.identity in self.EXCLUDED_IDENTITIES or card.tier > 6 or not 0 <= bucket < 24:
            return
        self.buckets[bucket].append(template_id)
        self.remaining[template_id] += 1

    def take_at(self, bucket, index):
        """One-based position in a zero-based bucket; zero means not found."""
        entries = self.buckets[bucket]
        if not entries or index == 0:
            return 0
        if not 1 <= index <= len(entries):
            raise IndexError('Pool position outside active entries')
        value = entries[index - 1]
        entries[index - 1] = entries[-1]
        entries.pop()
        self.remaining[value] -= 1
        return value

    def take_template(self, template_id, bucket=None):
        if bucket is None:
            for index, entries in enumerate(self.buckets):
                if template_id in entries:
                    return self.take_at(index, entries.index(template_id) + 1)
            return 0
        entries = self.buckets[bucket]
        return self.take_at(bucket, entries.index(template_id) + 1) if template_id in entries else 0

    def draw(self, rng, tier=0, races=(True, True, True, True)):
        if not -6 <= tier <= 6 or len(races) != 4:
            raise ValueError('Pool draw needs tier -6..6 and four race flags')
        first = 4 * (-tier - 1) if tier < 0 else 0
        last = 4 * abs(tier) if tier else 24
        eligible = range(first, last)
        total = sum(len(self.buckets[i]) for i in eligible if races[i % 4])
        if not total:
            return 0  # Empty draws consume no RNG.
        pick = rng.randint(1, total)
        for index in eligible:
            if races[index % 4]:
                count = len(self.buckets[index])
                if pick <= count:
                    return self.take_at(index, pick)
                pick -= count
        raise AssertionError('Pool draw exhausted a nonempty total')

    def prepare_discover(self, rng, *, repeats=False, race=-1,
                         minimum=-1, maximum=-1, subtype=0, tag=0,
                         excluded=0, predicate=None):
        """Prepare up to ten candidates without removing them.

        A handwritten effect may supply an ordinary Python predicate for its
        extra restriction. No effect string is interpreted here.
        """
        locations = [(bucket, index, value)
                     for bucket, entries in enumerate(self.buckets)
                     for index, value in enumerate(entries, 1)]
        order = list(range(len(locations)))
        for index in range(len(order)):
            picked = rng.randint(0, len(order) - 1)
            order[index], order[picked] = order[picked], order[index]
        candidates = []
        seen = set()
        for index in order:
            bucket, position, value = locations[index]
            card = self.rules.templates[value]
            if ((race == -1 or race == card.race)
                    and card.identity not in (2, 4)
                    and (minimum == -1 or minimum <= card.tier)
                    and (maximum == -1 or maximum >= card.tier)
                    and (subtype == 0 or subtype == card.subtype)
                    and (tag == 0 or tag in card.tags)
                    and value != excluded
                    and (repeats or value not in seen)
                    and (predicate is None or predicate(card))):
                candidates.append((bucket, position, value))
                seen.add(value)
                if len(candidates) == 10:
                    break
        self.candidates = tuple(candidates)
        return tuple(item[2] for item in candidates)

    def take_discover(self, index):
        if index > len(self.candidates):
            return 0
        if index < 1:
            raise IndexError('Discover indices are one-based')
        bucket, _, value = self.candidates[index - 1]
        # Earlier removals invalidate saved positions; re-search the bucket.
        return self.take_template(value, bucket)

    def snapshot(self):
        return PoolSnapshot(tuple(tuple(b) for b in self.buckets),
                            tuple(self.remaining), self.candidates)

    def restore(self, snapshot):
        if not isinstance(snapshot, PoolSnapshot) or len(snapshot.buckets) != 24:
            raise ValueError('Invalid pool snapshot')
        if len(snapshot.remaining) != len(self.remaining):
            raise ValueError('Snapshot uses a different pool schema')
        buckets = [list(bucket) for bucket in snapshot.buckets]
        counts = [0] * len(self.remaining)
        for bucket_index, bucket in enumerate(buckets):
            for value in bucket:
                if value in self.banned_cards:
                    raise ValueError('Snapshot contains a banned pool card')
                card = self.rules.templates[value]
                if 4 * (card.tier - 1) + card.race != bucket_index:
                    raise ValueError('Snapshot card in wrong bucket')
                counts[value] += 1
        if tuple(counts) != snapshot.remaining:
            raise ValueError('Snapshot pool counts disagree with entries')
        if any(value in self.banned_cards for _, _, value in snapshot.candidates):
            raise ValueError('Snapshot contains a banned discover candidate')
        self.buckets = buckets
        self.remaining = counts
        self.candidates = snapshot.candidates

    def _restore_unchecked(self, snapshot):
        """Restore an internally produced snapshot, preserving bucket order."""
        self.buckets = [list(bucket) for bucket in snapshot.buckets]
        self.remaining = list(snapshot.remaining)
        self.candidates = snapshot.candidates

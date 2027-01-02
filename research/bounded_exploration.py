"""Opt-in discovery from abstention, with fresh validation and repair priority.

The caller supplies labeled Episode queries. A current label's polarity never
enters the trigger. This is a finite research controller, not native promotion.
"""
from collections import deque
from dataclasses import dataclass, field

from pattern_discovery import Discovery, Episode, discover, select
from rule_revision import RevisingLanguage


@dataclass(frozen=True)
class ExplorationPolicy:
    mode: str = 'abstention'
    window: int = 8
    minimum_abstentions: int = 4
    cooldown: int = 16
    period: int = 16
    phase: int = 0
    max_cycles: int = 6
    max_facts: int = 16
    max_queries: int = 8
    cost_per_unit: float = 0.1

    def __post_init__(self):
        positive = (self.window, self.minimum_abstentions, self.cooldown,
                    self.period, self.max_facts, self.max_queries)
        if (self.mode not in ('off', 'abstention', 'periodic') or
                any(type(x) is not int or x < 1 for x in positive) or
                type(self.phase) is not int or not 0 <= self.phase < self.period or
                type(self.max_cycles) is not int or self.max_cycles < 0 or
                self.minimum_abstentions > self.window or
                not 0 <= self.cost_per_unit < float('inf')):
            raise ValueError('invalid exploration policy')


@dataclass
class ExplorationCycle:
    targets: tuple
    start: int
    proposal: list[Episode] = field(default_factory=list)
    validation: list[Episode] = field(default_factory=list)
    discovery: Discovery | None = None


class ExploringLanguage(RevisingLanguage):
    """One exploration cycle alongside unchanged target-local repair semantics.

    Every attempt consumes a cycle allowance, including cancellations and
    unfinished attempts. Repair has an independent allowance. Complete step
    rollback, episode freshness, and run bounds are inherited from revision.
    """
    def __init__(self, selection, *, policy=None, block_size=4, max_steps=96,
                 max_examined=10000, max_repair_searches=8,
                 counterexample_limit=2, evidence_window=4):
        super().__init__(selection, block_size=block_size, max_steps=max_steps,
                         max_examined=max_examined, max_searches=max_repair_searches,
                         counterexample_limit=counterexample_limit,
                         evidence_window=evidence_window)
        self.policy = policy if policy is not None else ExplorationPolicy()
        self.windows = {}
        self.last_start = {}
        self.cycle = None
        self.requests = ()
        self.exploration_cycles = 0
        self.exploration_searches = self.exploration_examined = 0
        self.exploration_validations = 0
        self.events = []

    def step(self, episode):
        if (len(episode.facts) > self.policy.max_facts or
                len(episode.outcomes) > self.policy.max_queries):
            raise ValueError('episode exceeds exploration input bounds')
        return super().step(episode)

    def _event(self, kind, targets, **details):
        self.events.append(dict(kind=kind, step=len(self.steps),
                                targets=tuple((s.name, s.version, s.roles) for s in targets),
                                **details))

    def _before_feedback(self, episode, predictions):
        self.requests = ()
        if self.policy.mode == 'off':
            return
        unanswered = {}
        for query, prediction in zip(episode.outcomes, predictions):
            unanswered[query.symbol] = unanswered.get(query.symbol, False) or prediction == 0
        for symbol, abstained in unanswered.items():
            self.windows.setdefault(symbol, deque(maxlen=self.policy.window)).append(abstained)
        if self.cycle is not None or self.exploration_cycles >= self.policy.max_cycles:
            return
        index = len(self.steps)
        eligible = [s for s in sorted(unanswered) if s not in self.pending and
                    index - self.last_start.get(s, -self.policy.cooldown) >= self.policy.cooldown]
        if self.policy.mode == 'abstention':
            eligible = [s for s in eligible
                        if sum(self.windows[s]) >= self.policy.minimum_abstentions][:1]
        elif index % self.policy.period != self.policy.phase:
            eligible = []
        self.requests = tuple(eligible)
        if self.requests:
            self._event('request', self.requests, episode_id=episode.episode_id)

    def _after_feedback(self, episode, predictions):
        # A contradiction can cancel a request made before this label was read.
        if self.cycle is not None and any(s in self.pending for s in self.cycle.targets):
            self._event('cancel', self.cycle.targets, reason='counterexample_repair',
                        proposal_ids=tuple(e.episode_id for e in self.cycle.proposal),
                        validation_ids=tuple(e.episode_id for e in self.cycle.validation))
            self.cycle = None
        if self.requests and self.cycle is None:
            targets = tuple(s for s in self.requests if s not in self.pending)
            if targets:
                self.exploration_cycles += 1
                self.cycle = ExplorationCycle(targets, len(self.steps))
                for symbol in targets:
                    self.last_start[symbol] = len(self.steps)
                self._event('start', targets)
        if self.cycle is None:
            return ()
        cycle = self.cycle
        outcomes = tuple(a for a in episode.outcomes if a.symbol in cycle.targets)
        if not outcomes:
            return ()
        sample = Episode(episode.episode_id, episode.facts, outcomes)
        if cycle.discovery is None:
            cycle.proposal.append(sample)
            if len(cycle.proposal) == self.block_size:
                cycle.discovery = discover(cycle.proposal, max_examined=self.max_examined)
                self.exploration_searches += 1
                self.exploration_examined += cycle.discovery.examined
                self._event('propose', cycle.targets,
                            proposal_ids=cycle.discovery.episode_ids,
                            hypotheses=len(cycle.discovery.hypotheses),
                            examined=cycle.discovery.examined)
            return ()
        cycle.validation.append(sample)
        if len(cycle.validation) < self.block_size:
            return ()
        retained = tuple(self.active.values())
        chosen = select(cycle.discovery, cycle.validation, retained=retained,
                        cost_per_unit=self.policy.cost_per_unit)
        admitted = tuple(r.rule_id for r in chosen.schemas if r.rule_id not in self.active)
        for rule in chosen.schemas:
            if rule.rule_id in admitted:
                self.active[rule.rule_id] = rule
                self.strikes[rule.rule_id] = []
                self.quarantined.pop(rule.rule_id, None)
        self.exploration_validations += 1
        self._event('complete', cycle.targets, admitted=admitted,
                    proposal_ids=cycle.discovery.episode_ids,
                    validation_ids=tuple(e.episode_id for e in cycle.validation),
                    complexity_cost=chosen.complexity_cost)
        self.cycle = None
        return admitted

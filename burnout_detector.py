"""
Burnout pattern detection module.

Analyzes structured wellness history to assess burnout risk
using rule-based pattern matching over recent trends.
"""

from dataclasses import dataclass, field
from typing import Optional
from memory_store import StructuredMemory


@dataclass
class BurnoutAssessment:
    """Result of a burnout risk analysis."""
    risk_level: str                  # low | moderate | high | critical
    risk_score: float                # 0.0 – 1.0
    factors: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"🔥 **Burnout Risk: {self.risk_level.upper()}** (score {self.risk_score:.0%})",
            "",
            "**Contributing factors:**",
        ]
        for f in self.factors:
            lines.append(f"  • {f}")
        lines.append("")
        lines.append("**Recommendations:**")
        for r in self.recommendations:
            lines.append(f"  💡 {r}")
        return "\n".join(lines)


class BurnoutDetector:
    """Detects burnout patterns from structured wellness data."""

    # -- thresholds ----------------------------------------------------------
    LOW_SLEEP_THRESHOLD = 6.0       # hours
    HIGH_WORKLOAD_THRESHOLD = 7     # out of 10
    HIGH_FATIGUE_THRESHOLD = 7      # out of 10
    CONSECUTIVE_DAYS_ALERT = 3      # days of sustained bad metrics

    def __init__(self, structured_memory: StructuredMemory):
        self.memory = structured_memory

    def assess(self, lookback_days: int = 7) -> BurnoutAssessment:
        """Run a full burnout assessment over the last *lookback_days*."""
        entries = self.memory.get_entries_since(days=lookback_days)

        if not entries:
            return BurnoutAssessment(
                risk_level="unknown",
                risk_score=0.0,
                factors=["Not enough data to assess burnout risk."],
                recommendations=["Keep logging your daily wellness — I need a few days of data to spot patterns."],
            )

        score = 0.0
        factors = []
        recommendations = []

        # -- sleep analysis --------------------------------------------------
        sleep_vals = [e["sleep_hours"] for e in entries if e.get("sleep_hours") is not None]
        if sleep_vals:
            avg_sleep = sum(sleep_vals) / len(sleep_vals)
            low_sleep_count = sum(1 for s in sleep_vals if s < self.LOW_SLEEP_THRESHOLD)

            if avg_sleep < self.LOW_SLEEP_THRESHOLD:
                score += 0.25
                factors.append(f"Average sleep is only {avg_sleep:.1f}h (recommended ≥ {self.LOW_SLEEP_THRESHOLD}h)")
                recommendations.append("Prioritize getting at least 7 hours of sleep — it's the single biggest lever against burnout.")

            if low_sleep_count >= self.CONSECUTIVE_DAYS_ALERT:
                score += 0.15
                factors.append(f"Low sleep (<{self.LOW_SLEEP_THRESHOLD}h) recorded {low_sleep_count} times recently")
                recommendations.append("Consider a fixed bedtime and limiting screens 1 hour before sleep.")

        # -- workload analysis -----------------------------------------------
        workload_vals = [e["workload_level"] for e in entries if e.get("workload_level") is not None]
        if workload_vals:
            avg_workload = sum(workload_vals) / len(workload_vals)
            high_wl_count = sum(1 for w in workload_vals if w >= self.HIGH_WORKLOAD_THRESHOLD)

            if avg_workload >= self.HIGH_WORKLOAD_THRESHOLD:
                score += 0.25
                factors.append(f"Average workload is {avg_workload:.1f}/10 — consistently high")
                recommendations.append("Try to delegate or defer lower-priority tasks. Saying 'no' is a skill, not a weakness.")

            if high_wl_count >= self.CONSECUTIVE_DAYS_ALERT:
                score += 0.10
                factors.append(f"High workload (≥{self.HIGH_WORKLOAD_THRESHOLD}/10) reported {high_wl_count} times recently")
                recommendations.append("Schedule short breaks throughout the day — even 5 minutes helps reset focus.")

        # -- fatigue analysis ------------------------------------------------
        fatigue_vals = [e["fatigue_level"] for e in entries if e.get("fatigue_level") is not None]
        if fatigue_vals:
            avg_fatigue = sum(fatigue_vals) / len(fatigue_vals)
            high_fat_count = sum(1 for f in fatigue_vals if f >= self.HIGH_FATIGUE_THRESHOLD)

            if avg_fatigue >= self.HIGH_FATIGUE_THRESHOLD:
                score += 0.20
                factors.append(f"Average fatigue is {avg_fatigue:.1f}/10 — you're running on empty")
                recommendations.append("Consider taking a personal day or half-day to recharge. Recovery isn't optional.")

            if high_fat_count >= self.CONSECUTIVE_DAYS_ALERT:
                score += 0.10
                factors.append(f"High fatigue (≥{self.HIGH_FATIGUE_THRESHOLD}/10) reported {high_fat_count} times recently")

        # -- mood analysis ---------------------------------------------------
        moods = [e["mood"] for e in entries if e.get("mood")]
        negative_moods = {"stressed", "anxious", "frustrated", "angry", "upset", "sad", "depressed", "down", "worried"}
        if moods:
            neg_count = sum(1 for m in moods if m.lower() in negative_moods)
            neg_ratio = neg_count / len(moods)
            if neg_ratio > 0.5:
                score += 0.15
                factors.append(f"Negative mood reported {neg_count}/{len(moods)} times ({neg_ratio:.0%})")
                recommendations.append("Talking to someone you trust — friend, mentor, or counselor — can make a real difference.")

        # -- combo patterns --------------------------------------------------
        if sleep_vals and workload_vals:
            avg_s = sum(sleep_vals) / len(sleep_vals)
            avg_w = sum(workload_vals) / len(workload_vals)
            if avg_s < self.LOW_SLEEP_THRESHOLD and avg_w >= self.HIGH_WORKLOAD_THRESHOLD:
                score += 0.10
                factors.append("⚠ Dangerous combo: low sleep + high workload simultaneously")
                recommendations.append("This combination accelerates burnout fast. Please protect your rest tonight.")

        # clamp score
        score = min(score, 1.0)

        # determine risk level
        if score >= 0.7:
            risk_level = "critical"
        elif score >= 0.45:
            risk_level = "high"
        elif score >= 0.2:
            risk_level = "moderate"
        else:
            risk_level = "low"

        if not factors:
            factors.append("Your recent metrics look healthy — keep it up! 🌟")
            recommendations.append("Continue maintaining a balanced routine. You're doing well.")

        return BurnoutAssessment(
            risk_level=risk_level,
            risk_score=score,
            factors=factors,
            recommendations=recommendations,
        )

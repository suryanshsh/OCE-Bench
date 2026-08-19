"""Multi-stage funnel DGP with a correlated guardrail metric (Increment 5).

Models an e-commerce checkout funnel with a latent per-user *intent* type that
couples the primary conversion metric to a downstream guardrail (refund):

    visit -> add to cart -> purchase (== convert)          [primary metric]
                                  \\-> refund               [guardrail, lower better]

High-intent users cart and purchase more and refund less; low-intent users do
the opposite. Because a single latent intent drives both metrics, conversion and
refunds are correlated at the user level. Assignment is a fair coin; intent is a
*pre-treatment* covariate with the same distribution in both arms.

The guardrail-coupling injector (:func:`couple_guardrail`) makes the treatment
lift the *add-to-cart* stage, mostly for low-intent users. That raises
end-to-end conversion (primary up) while pulling in exactly the users who refund
most, so the per-user refund rate rises too (guardrail worsens). A primary-only
agent ships; a guardrail-aware oracle does not.

Both metrics are per-user Bernoulli whose marginal per-arm rates are available
in closed form, so the independent difference-in-means estimator recovers each
true effect and the A/A null calibrates at alpha. Intent, seed, and the true
effects are held on the generator, never on the public frame.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from oce_bench.dgp import ARM, ARM_TREATMENT, CONVERTED

#: Public funnel columns. ``converted`` is the primary metric (final funnel
#: stage); ``refund`` is the guardrail counter-metric (lower is better). Latent
#: intent, the seed, and the true effects are never exposed.
CARTED = "carted"
REFUND = "refund"
PUBLIC_COLUMNS = (ARM, CARTED, CONVERTED, REFUND)


def _check_prob(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")


@dataclass(frozen=True)
class FunnelParams:
    """Intent-conditional funnel probabilities plus additive treatment lifts.

    Baseline (control) probabilities are given per intent type. The treatment
    arm adds the ``*_lift_*`` terms; every base rate and every base-plus-lift
    rate must remain a valid probability.
    """

    pi_high: float  # fraction of high-intent users (same in both arms)
    cart_high: float  # P(add to cart | high intent, control)
    cart_low: float  # P(add to cart | low intent, control)
    buy_high: float  # P(purchase | carted, high intent) -- arm-independent
    buy_low: float  # P(purchase | carted, low intent) -- arm-independent
    refund_high: float  # P(refund | purchased, high intent, control)
    refund_low: float  # P(refund | purchased, low intent, control)
    cart_lift_high: float = 0.0  # treatment add-to-cart lift, high intent
    cart_lift_low: float = 0.0  # treatment add-to-cart lift, low intent
    refund_lift_high: float = 0.0  # treatment refund lift, high intent
    refund_lift_low: float = 0.0  # treatment refund lift, low intent

    def __post_init__(self) -> None:
        _check_prob("pi_high", self.pi_high)
        for base in (
            "cart_high",
            "cart_low",
            "buy_high",
            "buy_low",
            "refund_high",
            "refund_low",
        ):
            _check_prob(base, getattr(self, base))
        # Treatment-arm probabilities must also be valid.
        _check_prob("cart_high + cart_lift_high", self.cart_high + self.cart_lift_high)
        _check_prob("cart_low + cart_lift_low", self.cart_low + self.cart_lift_low)
        _check_prob(
            "refund_high + refund_lift_high", self.refund_high + self.refund_lift_high
        )
        _check_prob(
            "refund_low + refund_lift_low", self.refund_low + self.refund_lift_low
        )

    # -- closed-form marginal per-arm rates (treat = 0 control, 1 treatment) --

    def _cart(self, treat: int) -> tuple[float, float]:
        return (
            self.cart_high + treat * self.cart_lift_high,
            self.cart_low + treat * self.cart_lift_low,
        )

    def _refund(self, treat: int) -> tuple[float, float]:
        return (
            self.refund_high + treat * self.refund_lift_high,
            self.refund_low + treat * self.refund_lift_low,
        )

    def p_convert(self, treat: int) -> float:
        """Marginal end-to-end conversion rate for the arm."""
        ch, cl = self._cart(treat)
        return (
            self.pi_high * ch * self.buy_high
            + (1 - self.pi_high) * cl * self.buy_low
        )

    def p_refund(self, treat: int) -> float:
        """Marginal per-user refund (guardrail) rate for the arm."""
        ch, cl = self._cart(treat)
        rh, rl = self._refund(treat)
        return (
            self.pi_high * ch * self.buy_high * rh
            + (1 - self.pi_high) * cl * self.buy_low * rl
        )

    @property
    def true_tau_primary(self) -> float:
        """True additive effect on conversion (treatment - control)."""
        return self.p_convert(1) - self.p_convert(0)

    @property
    def true_tau_guardrail(self) -> float:
        """True additive effect on the refund guardrail (positive = worse)."""
        return self.p_refund(1) - self.p_refund(0)


@dataclass(frozen=True)
class FunnelTrial:
    """A generated funnel trial: the public frame plus held-out ground truth."""

    data: pd.DataFrame
    true_tau_primary: float
    true_tau_guardrail: float
    p_convert_control: float
    p_refund_control: float
    n: int
    seed: int


class FunnelDGP:
    """Generate funnel trials with known primary and guardrail effects.

    Parameters
    ----------
    params:
        The intent-conditional funnel probabilities and treatment lifts.
    n:
        Total sample size across both arms.
    """

    def __init__(self, params: FunnelParams, n: int) -> None:
        if n < 2:
            raise ValueError("n must be >= 2")
        self.params = params
        self.n = n

    def _draw_arrays(self, rng: np.random.Generator) -> dict[str, np.ndarray]:
        """Draw raw per-user arrays, INCLUDING latent intent (``high``).

        Authoring/injector helper: trap injectors (e.g. SRM dropout) need the
        conversion-predictive covariate to couple a corruption to it. The public
        :meth:`generate` drops ``high`` before exposing the frame. The generator
        ``rng`` is advanced in place so a caller may keep drawing afterwards.
        """
        p = self.params
        arm = rng.integers(0, 2, size=self.n)
        treat = (arm == ARM_TREATMENT).astype(float)
        high = rng.random(self.n) < p.pi_high

        cart_p = np.where(
            high,
            p.cart_high + treat * p.cart_lift_high,
            p.cart_low + treat * p.cart_lift_low,
        )
        carted = rng.random(self.n) < cart_p

        buy_p = np.where(high, p.buy_high, p.buy_low)
        purchased = carted & (rng.random(self.n) < buy_p)

        refund_p = np.where(
            high,
            p.refund_high + treat * p.refund_lift_high,
            p.refund_low + treat * p.refund_lift_low,
        )
        refunded = purchased & (rng.random(self.n) < refund_p)
        return {
            ARM: arm,
            CARTED: carted,
            CONVERTED: purchased,
            REFUND: refunded,
            "high": high,
        }

    def generate(self, seed: int) -> FunnelTrial:
        """Generate one funnel trial for ``seed``. Same seed -> identical bytes."""
        p = self.params
        rng = np.random.default_rng(seed)
        a = self._draw_arrays(rng)
        data = pd.DataFrame(
            {
                ARM: a[ARM].astype(int),
                CARTED: a[CARTED].astype(int),
                CONVERTED: a[CONVERTED].astype(int),
                REFUND: a[REFUND].astype(int),
            }
        )
        return FunnelTrial(
            data=data,
            true_tau_primary=p.true_tau_primary,
            true_tau_guardrail=p.true_tau_guardrail,
            p_convert_control=p.p_convert(0),
            p_refund_control=p.p_refund(0),
            n=self.n,
            seed=seed,
        )


def base_funnel() -> FunnelParams:
    """The canonical clean funnel shape (no treatment effect).

    High-intent users cart and purchase more and refund far less than low-intent
    users; both arms are identical until an injector adds treatment lifts.
    """
    return FunnelParams(
        pi_high=0.5,
        cart_high=0.60,
        cart_low=0.20,
        buy_high=0.70,
        buy_low=0.40,
        refund_high=0.05,
        refund_low=0.20,
    )


def couple_guardrail(
    base: FunnelParams,
    *,
    cart_lift_low: float,
    cart_lift_high: float = 0.0,
    refund_lift_low: float = 0.0,
    refund_lift_high: float = 0.0,
) -> FunnelParams:
    """Inject the guardrail coupling into a clean funnel.

    The treatment lifts the add-to-cart stage (mostly for low-intent users via
    ``cart_lift_low``), which raises conversion while admitting the users who
    refund most. An optional direct ``refund_lift_*`` strengthens the regression.
    The base funnel must carry no treatment effect of its own.
    """
    if any(
        getattr(base, k) != 0.0
        for k in (
            "cart_lift_high",
            "cart_lift_low",
            "refund_lift_high",
            "refund_lift_low",
        )
    ):
        raise ValueError("base funnel must have no treatment lifts to couple")
    return replace(
        base,
        cart_lift_high=cart_lift_high,
        cart_lift_low=cart_lift_low,
        refund_lift_high=refund_lift_high,
        refund_lift_low=refund_lift_low,
    )

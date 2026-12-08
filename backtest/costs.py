"""Date-Aware NEPSE Transaction Cost, WACC & Capital Gains Tax (CGT) Engine.

Implements exact Nepal Stock Exchange (NEPSE), SEBON, and CDSC/Meroshare
transaction friction on both buy and sell sides:
1. Whole-Trade Tiered Equity Brokerage (minimum Rs. 10):
   - Up to Rs. 50,000: 0.36%
   - Rs. 50,001 – Rs. 5,00,000: 0.33%
   - Rs. 5,00,001 – Rs. 20,00,000: 0.31%
   - Rs. 20,00,001 – Rs. 1,00,00,000: 0.27%
   - Above Rs. 1,00,00,000: 0.24%
2. SEBON Regulatory Fee: 0.015% of gross trade value (buy & sell).
3. CDSC DP Charge: Rs. 25.00 flat per scrip per settlement day (buy & sell).
4. Meroshare WACC & Date-Aware CGT on Profitable Sells Only:
   - WACC includes buy-side brokerage, SEBON fee, and DP charge.
   - Pre-2026-09-22: Individual 5.0% (>365 days) / 7.5% (<=365 days); Institutional 10.0%.
   - From 2026-09-22 onward: Individual 3.75% (>365 days) / 5.0% (<=365 days); Institutional 10.0%.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import StrEnum

from config.nepse_constants import (
    BROKERAGE_MIN_FEE_NPR,
    BROKERAGE_SLABS,
    DP_FEE_FLAT_NPR,
    SEBON_FEE_RATE,
)
from config.nepse_rules import get_cgt_rule


class InvestorType(StrEnum):
    """NEPSE investor tax classification."""

    INDIVIDUAL = "INDIVIDUAL"
    INSTITUTIONAL = "INSTITUTIONAL"


@dataclass(frozen=True)
class BuyCostBreakdown:
    """Exact buy-side cash outflow and WACC per share."""

    quantity: int
    price: float
    gross_amount: float
    brokerage_rate: float
    brokerage_fee: float
    sebon_fee: float
    dp_fee: float
    total_fees: float
    total_cash_outflow: float
    wacc_per_share: float


@dataclass(frozen=True)
class SellCostBreakdown:
    """Exact sell-side friction, date-aware CGT, and net cash settlement."""

    quantity: int
    price: float
    gross_amount: float
    brokerage_rate: float
    brokerage_fee: float
    sebon_fee: float
    dp_fee: float
    total_sell_fees: float
    cost_basis: float
    taxable_gain: float
    holding_calendar_days: int
    cgt_rate: float
    cgt_amount: float
    total_friction: float
    net_settlement_proceeds: float
    net_realized_pnl: float


def get_brokerage_rate(gross_amount_npr: float) -> float:
    """Return the applicable whole-trade SEBON equity brokerage rate."""
    if gross_amount_npr <= 0.0:
        raise ValueError(f"gross_amount_npr must be strictly positive, got {gross_amount_npr}")
    for slab in BROKERAGE_SLABS:
        if slab.upper_bound_npr is None or gross_amount_npr <= slab.upper_bound_npr:
            return slab.rate
    return BROKERAGE_SLABS[-1].rate


def compute_brokerage_fee(gross_amount_npr: float) -> tuple[float, float]:
    """Compute ``(brokerage_rate, brokerage_fee_npr)`` applying Rs. 10 floor."""
    rate = get_brokerage_rate(gross_amount_npr)
    fee = max(BROKERAGE_MIN_FEE_NPR, gross_amount_npr * rate)
    return rate, round(fee, 4)


def compute_buy_costs(
    quantity: int,
    fill_price: float,
    charge_dp_fee: bool = True,
) -> BuyCostBreakdown:
    """Calculate exact NEPSE buy-side transaction fees and Meroshare WACC."""
    if quantity <= 0:
        raise ValueError(f"Buy quantity must be positive, got {quantity}")
    if fill_price <= 0.0:
        raise ValueError(f"Buy fill_price must be positive, got {fill_price}")

    gross = float(quantity) * float(fill_price)
    rate, brokerage = compute_brokerage_fee(gross)
    sebon = round(gross * SEBON_FEE_RATE, 4)
    dp = DP_FEE_FLAT_NPR if charge_dp_fee else 0.0
    total_fees = round(brokerage + sebon + dp, 4)
    total_outflow = round(gross + total_fees, 4)
    wacc = total_outflow / float(quantity)

    return BuyCostBreakdown(
        quantity=quantity,
        price=float(fill_price),
        gross_amount=round(gross, 4),
        brokerage_rate=rate,
        brokerage_fee=brokerage,
        sebon_fee=sebon,
        dp_fee=dp,
        total_fees=total_fees,
        total_cash_outflow=total_outflow,
        wacc_per_share=wacc,
    )


def update_wacc(
    existing_qty: int,
    existing_wacc: float,
    new_buy: BuyCostBreakdown,
) -> float:
    """Update Meroshare Weighted Average Cost (WACC) when adding to an existing lot."""
    total_qty = existing_qty + new_buy.quantity
    if total_qty <= 0:
        raise ValueError("Combined quantity must be positive")
    total_cost = float(existing_qty) * float(existing_wacc) + new_buy.total_cash_outflow
    return total_cost / float(total_qty)


def resolve_cgt_rate(
    sell_date: date,
    holding_calendar_days: int,
    investor_type: InvestorType = InvestorType.INDIVIDUAL,
) -> float:
    """Resolve exact date-aware NEPSE Capital Gains Tax rate."""
    rule = get_cgt_rule(sell_date)
    if investor_type == InvestorType.INSTITUTIONAL:
        return rule.institutional_rate
    if holding_calendar_days > rule.long_term_holding_days:
        return rule.individual_long_term_rate
    return rule.individual_short_term_rate


def compute_sell_costs(
    quantity: int,
    fill_price: float,
    wacc_per_share: float,
    buy_date: date,
    sell_date: date,
    investor_type: InvestorType = InvestorType.INDIVIDUAL,
    charge_dp_fee: bool = True,
) -> SellCostBreakdown:
    """Calculate exact NEPSE sell-side fees, WACC taxable gain, and date-aware CGT.

    CGT is assessed strictly on positive net pre-tax capital gains:
        ``Taxable_Gain = (Gross_Sell - Sell_Brokerage - Sell_SEBON - Sell_DP) - (Qty * WACC)``
    """
    if quantity <= 0:
        raise ValueError(f"Sell quantity must be positive, got {quantity}")
    if fill_price <= 0.0:
        raise ValueError(f"Sell fill_price must be positive, got {fill_price}")
    if sell_date < buy_date:
        raise ValueError(f"sell_date ({sell_date}) cannot precede buy_date ({buy_date})")

    gross = float(quantity) * float(fill_price)
    rate, brokerage = compute_brokerage_fee(gross)
    sebon = round(gross * SEBON_FEE_RATE, 4)
    dp = DP_FEE_FLAT_NPR if charge_dp_fee else 0.0
    total_sell_fees = round(brokerage + sebon + dp, 4)

    cost_basis = float(quantity) * float(wacc_per_share)
    net_pre_tax = gross - total_sell_fees
    taxable_gain = net_pre_tax - cost_basis

    holding_days = (sell_date - buy_date).days
    cgt_rate = resolve_cgt_rate(
        sell_date=sell_date,
        holding_calendar_days=holding_days,
        investor_type=investor_type,
    )
    cgt_amount = round(taxable_gain * cgt_rate, 4) if taxable_gain > 0.0 else 0.0

    net_proceeds = round(net_pre_tax - cgt_amount, 4)
    net_pnl = round(net_proceeds - cost_basis, 4)
    total_friction = round(total_sell_fees + cgt_amount, 4)

    return SellCostBreakdown(
        quantity=quantity,
        price=float(fill_price),
        gross_amount=round(gross, 4),
        brokerage_rate=rate,
        brokerage_fee=brokerage,
        sebon_fee=sebon,
        dp_fee=dp,
        total_sell_fees=total_sell_fees,
        cost_basis=round(cost_basis, 4),
        taxable_gain=round(taxable_gain, 4),
        holding_calendar_days=holding_days,
        cgt_rate=cgt_rate if taxable_gain > 0.0 else 0.0,
        cgt_amount=cgt_amount,
        total_friction=total_friction,
        net_settlement_proceeds=net_proceeds,
        net_realized_pnl=net_pnl,
    )

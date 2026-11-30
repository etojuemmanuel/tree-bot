"""Order submission and reconciliation with the broker.

Principle: never assume an order was accepted or rejected until broker state proves it.
  1. The intent is written to the database BEFORE the order is sent.
  2. Every order carries a unique client id ("tm<node>a<attempt>").
  3. On any ambiguous failure the engine looks the order up by client id instead of resending.
  4. reconcile() compares database and broker every tick, and after every restart.
"""
import math

from .models import BrokerPending, BrokerReject, Mode
from .costs import extra_cost_price

PREFIX = "tm"


class ExecutionEngine:
    def __init__(self, db, broker, tree, kill, cfg):
        self.db, self.broker, self.tree, self.kill, self.cfg = db, broker, tree, kill, cfg

    # ---------------- submit ----------------
    def submit(self, node_id, sig, spec, volume, risk_amount, now) -> bool:
        node = self.db.node(node_id)
        attempts = (node["attempts"] or 0) + 1
        cid = f"{PREFIX}{node_id}a{attempts}"
        bid, ask = self.broker.quote(sig.symbol)
        entry = ask if sig.side == "BUY" else bid
        d = sig.stop_distance
        sgn = 1 if sig.side == "BUY" else -1
        sl = round(entry - sgn * d, spec.digits)
        tp = round(entry + sgn * self.cfg.rr * d, spec.digits)

        self.db.update_node(node_id, state="SENDING", client_id=cid, attempts=attempts,
                            symbol=sig.symbol, side=sig.side, volume=volume,
                            requested_volume=volume, risk_amount=risk_amount,
                            entry=entry, sl=sl, tp=tp, sent_ts=now)
        self.db.audit("exec", "order_intent", {"node": node_id, "cid": cid, "vol": volume})
        try:
            pos = self.broker.send_market(cid, sig.symbol, sig.side, volume, sl, tp)
        except BrokerPending as e:
            self.kill.trigger(Mode.PAUSE, "broker_execution_pending")
            self.db.audit("exec", "order_pending_verification", {
                "node": node_id, "cid": cid, "reason": str(e)
            })
            return False
        except BrokerReject as e:
            self._failed(node_id, f"rejected: {e}")
            return False
        except Exception as e:                       # ambiguous: do NOT assume anything
            self.db.audit("exec", "order_ambiguous", {"node": node_id, "cid": cid, "err": repr(e)})
            return self._resolve(node_id, cid, now)

        return self._adopt_position(node_id, pos, now, "position_adopted")

    def _adopt_position(self, node_id, pos, now, event_type):
        """Persist the actual broker position, then verify it against order intent."""
        node = self.db.node(node_id)
        cid = node.get("client_id")

        try:
            actual_volume = float(pos.volume)
            requested_volume = float(node.get("requested_volume"))
            ticket = pos.ticket
            entry = float(pos.open_price)

            if (
                not math.isfinite(actual_volume) or actual_volume <= 0
                or not math.isfinite(requested_volume) or requested_volume <= 0
                or not math.isfinite(entry) or entry <= 0
                or isinstance(ticket, bool) or not isinstance(ticket, int)
                or ticket <= 0
            ):
                raise ValueError("invalid broker position or requested volume")
        except (AttributeError, TypeError, ValueError, OverflowError) as e:
            self.kill.trigger(Mode.PAUSE, "execution_volume_unverified")
            self.db.audit("exec", "execution_volume_unverified", {
                "node": node_id, "cid": cid, "error": repr(e)
            })
            return False

        # Persist the real position before pausing, so risk reconciliation can
        # account for the exposure even when the fill differs from the request.
        self.db.update_node(
            node_id, state="OPEN", ticket=ticket, entry=entry,
            volume=actual_volume, opened_ts=now
        )
        self.db.audit("exec", event_type, {
            "node": node_id, "cid": cid, "ticket": ticket,
            "requested_volume": requested_volume,
            "executed_volume": actual_volume,
        })

        if actual_volume < requested_volume - 1e-9:
            self.kill.trigger(Mode.PAUSE, "partial_fill_detected")
            self.db.audit("exec", "partial_fill_detected", {
                "node": node_id, "cid": cid,
                "requested_volume": requested_volume,
                "executed_volume": actual_volume,
                "ticket": ticket,
            })
        elif actual_volume > requested_volume + 1e-9:
            self.kill.trigger(Mode.PAUSE, "execution_volume_mismatch")
            self.db.audit("exec", "execution_volume_mismatch", {
                "node": node_id, "cid": cid,
                "requested_volume": requested_volume,
                "executed_volume": actual_volume,
                "ticket": ticket,
            })
        return True

    def _resolve(self, node_id, cid, now) -> bool:
        try:
            pos = self.broker.find_position(cid)
            if pos:
                return self._adopt_position(
                    node_id, pos, now, "ambiguous_resolved_open"
                )
            closed = self.broker.closed_trade(cid)
            if closed:
                self.db.update_node(node_id, state="OPEN", opened_ts=now)
                self.tree.on_closed(node_id, closed.net_pnl, now)
                return True
            # A missing first lookup is not proof that the broker rejected the order.
            # Keep SENDING so reconciliation reserves its approved risk during grace.
            self.kill.trigger(Mode.PAUSE, "ambiguous_order_state")
            self.db.audit("exec", "ambiguous_unconfirmed", {
                "node": node_id, "cid": cid
            })
            return False
        except Exception as e:                       # cannot verify -> stay SENDING and stop trading
            self.kill.trigger(Mode.PAUSE, "ambiguous_order_state")
            self.db.audit("exec", "ambiguous_unresolved", {"node": node_id, "err": repr(e)})
            return False

    def _failed(self, node_id, why):
        node = self.db.node(node_id)
        state = "CANCELLED" if node["level"] == 0 else "QUEUED"   # a child's budget is kept
        self.db.update_node(node_id, state=state)
        self.db.audit("exec", "order_failed", {"node": node_id, "why": why})

    def _pause_live_risk(self, reason, details=None):
        if self.kill.trigger(Mode.PAUSE, reason):
            self.db.audit("risk", "live_risk_verification_failed", {
                "reason": reason, **(details or {})
            })
        return False

    def _refresh_live_risk(self, live, acct=None, now=None, pending_by_client=None):
        """Recalculate verified exposure and reserve risk for unconfirmed sends."""
        try:
            demo_cap_pct = float(
                getattr(self.cfg, "demo_risk_cap_pct", 0.0) or 0.0
            )
            if not math.isfinite(demo_cap_pct) or demo_cap_pct < 0:
                return self._pause_live_risk("live_risk_invalid_demo_cap")
        except (TypeError, ValueError, OverflowError):
            return self._pause_live_risk("live_risk_invalid_demo_cap")

        if acct is None:
            try:
                acct = self.broker.account()
            except Exception as e:
                return self._pause_live_risk(
                    "live_risk_account_unavailable", {"error": repr(e)}
                )

        if demo_cap_pct > 0 and not acct.is_demo:
            return self._pause_live_risk("live_risk_demo_account_required")

        if demo_cap_pct > 0 and any(
            not (p.client_id or "").startswith(PREFIX) for p in live
        ):
            return self._pause_live_risk("live_risk_unmanaged_position")

        tagged = [
            p for p in live if (p.client_id or "").startswith(PREFIX)
        ]
        client_ids = [p.client_id for p in tagged]
        tickets = [p.ticket for p in tagged]

        if len(client_ids) != len(set(client_ids)):
            return self._pause_live_risk("live_risk_duplicate_client_id")
        if len(tickets) != len(set(tickets)):
            return self._pause_live_risk("live_risk_duplicate_ticket")

        nodes = self.db.nodes("OPEN", "SENDING")
        node_ids = [n["client_id"] for n in nodes]

        if any(not cid for cid in node_ids):
            return self._pause_live_risk("live_risk_node_missing_client_id")
        if len(node_ids) != len(set(node_ids)):
            return self._pause_live_risk("live_risk_duplicate_database_client_id")

        positions_by_id = {p.client_id: p for p in tagged}
        total_live_risk = 0.0
        matched_position_ids = set()

        for node in nodes:
            cid = node["client_id"]
            pos = positions_by_id.get(cid)

            if pos is None:
                # An unconfirmed submission remains a risk reservation even
                # after the visibility grace period. Time alone cannot prove
                # that the broker rejected or cancelled the request.
                if node["state"] == "SENDING":
                    try:
                        planned_risk = float(node["risk_amount"])
                    except (TypeError, ValueError, OverflowError):
                        planned_risk = float("nan")

                    if not math.isfinite(planned_risk) or planned_risk <= 0:
                        return self._pause_live_risk(
                            "live_risk_invalid_pending_reservation",
                            {"client_id": cid},
                        )

                    self.db.update_node(
                        node["node_id"], live_risk_amount=None
                    )
                    total_live_risk += planned_risk

                    try:
                        sent_ts = float(node["sent_ts"])
                        current_ts = float(now) if now is not None else sent_ts
                        age = current_ts - sent_ts
                        grace = float(self.cfg.send_grace_s)
                        if (
                            not math.isfinite(sent_ts)
                            or not math.isfinite(age)
                            or not math.isfinite(grace)
                            or grace < 0
                            or age < 0
                        ):
                            raise ValueError("invalid pending-order timing")
                    except (TypeError, ValueError, OverflowError):
                        age = float("inf")
                        grace = 0.0

                    if age > grace:
                        return self._pause_live_risk(
                            "live_risk_position_missing",
                            {
                                "client_id": cid,
                                "reserved_risk": planned_risk,
                                "age_seconds": age,
                            },
                        )
                    continue

                return self._pause_live_risk(
                    "live_risk_position_missing", {"client_id": cid}
                )

            matched_position_ids.add(cid)

            if (
                node["ticket"] is None
                or pos.ticket != node["ticket"]
                or pos.symbol != node["symbol"]
                or pos.side != node["side"]
            ):
                return self._pause_live_risk(
                    "live_risk_position_mismatch", {"client_id": cid}
                )

            try:
                volume = float(pos.volume)
                entry = float(pos.open_price)
                stop = float(pos.sl)

                if (
                    pos.side not in ("BUY", "SELL")
                    or not all(math.isfinite(v) for v in (volume, entry, stop))
                    or volume <= 0
                    or entry <= 0
                    or stop <= 0
                ):
                    return self._pause_live_risk(
                        "live_risk_invalid_position_data", {"client_id": cid}
                    )

                spec = self.broker.spec(pos.symbol)
                tick_size = float(spec.tick_size)
                tick_value = float(spec.tick_value)

                if (
                    not math.isfinite(tick_size)
                    or not math.isfinite(tick_value)
                    or tick_size <= 0
                    or tick_value <= 0
                ):
                    return self._pause_live_risk(
                        "live_risk_invalid_symbol_spec",
                        {"client_id": cid, "symbol": pos.symbol},
                    )

                extra_cost = float(extra_cost_price(spec, self.cfg))
                if not math.isfinite(extra_cost) or extra_cost < 0:
                    return self._pause_live_risk(
                        "live_risk_invalid_cost_data", {"client_id": cid}
                    )

                # Only adverse movement from entry to SL is price risk.
                # A break-even or profit-locking stop has zero price risk;
                # commissions and slippage remain reserved separately.
                stop_distance = (
                    max(0.0, entry - stop)
                    if pos.side == "BUY"
                    else max(0.0, stop - entry)
                )
                loss_per_lot = (
                    (stop_distance + extra_cost) / tick_size
                ) * tick_value
                live_risk = volume * loss_per_lot

                if not math.isfinite(live_risk) or live_risk < 0:
                    return self._pause_live_risk(
                        "live_risk_calculation_invalid", {"client_id": cid}
                    )

                # Reserve the actual filled-position risk PLUS a proportional
                # share of planned risk for the still-pending remainder.
                # Using max(actual, planned) can understate combined exposure
                # when the filled position's stop has moved farther away.
                if cid in (pending_by_client or {}):
                    try:
                        planned_risk = float(node["risk_amount"])
                        requested_volume = float(node["requested_volume"])
                        remaining_volume = float(
                            pending_by_client[cid]["volume"]
                        )
                    except (TypeError, ValueError, OverflowError, KeyError):
                        planned_risk = float("nan")
                        requested_volume = float("nan")
                        remaining_volume = float("nan")

                    if (
                        not all(math.isfinite(v) for v in (
                            planned_risk, requested_volume, remaining_volume
                        ))
                        or planned_risk <= 0
                        or requested_volume <= 0
                        or remaining_volume <= 0
                        or remaining_volume > requested_volume
                    ):
                        return self._pause_live_risk(
                            "live_risk_invalid_residual_reservation",
                            {"client_id": cid},
                        )

                    residual_risk = (
                        planned_risk * remaining_volume / requested_volume
                    )
                    if not math.isfinite(residual_risk):
                        return self._pause_live_risk(
                            "live_risk_calculation_invalid",
                            {"client_id": cid},
                        )

                    live_risk += residual_risk

                self.db.update_node(
                    node["node_id"], live_risk_amount=live_risk
                )
                total_live_risk += live_risk

            except Exception as e:
                return self._pause_live_risk(
                    "live_risk_calculation_failed",
                    {"client_id": cid, "error": repr(e)},
                )

        if matched_position_ids != set(positions_by_id):
            return self._pause_live_risk(
                "live_risk_unmatched_broker_position",
                {
                    "unmatched_client_ids": sorted(
                        set(positions_by_id) - matched_position_ids
                    )
                },
            )

        try:
            equity = float(acct.equity)
            allocation = float(
                getattr(self.cfg, "allocated_capital", 0.0) or 0.0
            )
        except (TypeError, ValueError, OverflowError, AttributeError):
            return self._pause_live_risk("live_risk_invalid_account_values")

        if not math.isfinite(equity) or equity <= 0:
            return self._pause_live_risk("live_risk_invalid_equity")
        if not math.isfinite(allocation) or allocation < 0:
            return self._pause_live_risk("live_risk_invalid_allocation")

        risk_equity = min(equity, allocation) if allocation > 0 else equity

        if demo_cap_pct > 0:
            cap = demo_cap_pct * risk_equity
            if total_live_risk > cap + 1e-9:
                return self._pause_live_risk(
                    "live_risk_demo_cap_exceeded",
                    {"live_risk": total_live_risk, "demo_cap": cap},
                )

        return True

    # ---------------- reconcile ----------------
    def reconcile(self, now, acct=None) -> list:
        try:
            live = self.broker.positions()
        except Exception as e:
            self.kill.trigger(Mode.PAUSE, "broker_unreachable")
            self.db.audit("exec", "reconcile_failed", {"err": repr(e)})
            return []

        # In capped demo mode, unmanaged positions make account-wide risk unknown.
        try:
            demo_cap = float(getattr(self.cfg, "demo_risk_cap_pct", 0.0) or 0.0)
            if not math.isfinite(demo_cap) or demo_cap < 0:
                self._pause_live_risk("live_risk_invalid_demo_cap")
                return []
        except (TypeError, ValueError, OverflowError):
            self._pause_live_risk("live_risk_invalid_demo_cap")
            return []

        unmanaged = [
            p for p in live
            if not (p.client_id or "").startswith(PREFIX)
        ]
        if demo_cap > 0 and unmanaged:
            if self.kill.trigger(Mode.PAUSE, "unmanaged_position"):
                self.db.audit("risk", "unmanaged_positions_detected", {
                    "tickets": [p.ticket for p in unmanaged],
                    "symbols": [p.symbol for p in unmanaged],
                })

        tagged = {
            p.client_id: p for p in live
            if (p.client_id or "").startswith(PREFIX)
        }

        # Active pending orders are separate from open positions in MT5.
        # If the broker cannot report them reliably, reconciliation is unsafe.
        pending_orders_fn = getattr(self.broker, "pending_orders", None)
        if not callable(pending_orders_fn):
            self.kill.trigger(Mode.PAUSE, "pending_order_visibility_unavailable")
            self.db.audit("exec", "pending_order_visibility_unavailable", {
                "broker": type(self.broker).__name__,
            })
            return []

        try:
            pending_orders = pending_orders_fn()
        except Exception as e:
            self.kill.trigger(Mode.PAUSE, "pending_order_query_failed")
            self.db.audit("exec", "pending_order_query_failed", {
                "error": repr(e),
            })
            return []

        all_nodes = self.db.nodes()
        known_nodes = {
            n["client_id"]: n for n in all_nodes if n.get("client_id")
        }

        pending_by_client = {}
        pending_tickets = set()

        for order in pending_orders:
            if not isinstance(order, dict):
                self._pause_live_risk("pending_order_invalid_record")
                return []

            cid = order.get("client_id") or ""
            if not cid.startswith(PREFIX):
                if demo_cap > 0:
                    self.kill.trigger(Mode.PAUSE, "unmanaged_pending_order")
                    self.db.audit("risk", "unmanaged_pending_order", {
                        "ticket": order.get("ticket"),
                        "symbol": order.get("symbol"),
                    })
                    return []
                continue

            node = known_nodes.get(cid)
            if node is None:
                self.kill.trigger(Mode.PAUSE, "orphan_pending_order")
                self.db.audit("exec", "orphan_pending_order", {
                    "client_id": cid,
                    "ticket": order.get("ticket"),
                })
                return []

            ticket = order.get("ticket")
            symbol = order.get("symbol")
            try:
                # Broker order tickets must be integer identifiers. Do not
                # silently truncate floats or accept booleans as ticket IDs.
                if isinstance(ticket, bool) or not isinstance(ticket, int):
                    raise ValueError("pending ticket is not an integer")
                remaining = float(order.get("volume"))
                requested = float(node.get("requested_volume"))
                filled = float(tagged[cid].volume) if cid in tagged else 0.0
            except (TypeError, ValueError, OverflowError):
                self._pause_live_risk(
                    "pending_order_invalid_identity_or_volume",
                    {"client_id": cid, "ticket": ticket},
                )
                return []

            if (
                ticket <= 0
                or ticket in pending_tickets
                or cid in pending_by_client
                or symbol != node.get("symbol")
                or not all(math.isfinite(v) for v in (remaining, requested, filled))
                or remaining <= 0
                or requested <= 0
                or filled < 0
                or filled + remaining > requested + 1e-8
                or node["state"] not in ("SENDING", "OPEN")
            ):
                self._pause_live_risk(
                    "pending_order_invalid_or_duplicate",
                    {
                        "client_id": cid,
                        "ticket": ticket,
                        "symbol": symbol,
                        "node_symbol": node.get("symbol"),
                        "filled_volume": filled,
                        "pending_volume": remaining,
                        "requested_volume": requested,
                        "node_state": node["state"],
                    },
                )
                return []

            pending_tickets.add(ticket)
            pending_by_client[cid] = order

            if cid in tagged:
                self.kill.trigger(Mode.PAUSE, "live_risk_residual_order")
                self.db.audit("exec", "live_risk_residual_order", {
                    "client_id": cid,
                    "ticket": ticket,
                    "node_state": node["state"],
                    "filled_volume": filled,
                    "pending_volume": remaining,
                    "requested_volume": requested,
                })

        closed_nodes = []

        for n in self.db.nodes("OPEN", "SENDING", "QUEUED", "CANCELLED"):
            cid, pos = n["client_id"], tagged.get(n["client_id"])
            if not cid:
                continue
            if n["state"] in ("QUEUED", "CANCELLED"):          # a late fill we had written off
                if pos:
                    self._adopt_position(
                        n["node_id"], pos, now, "late_fill_adopted"
                    )
                continue
            if pos:
                if n["state"] == "SENDING":
                    self._adopt_position(
                        n["node_id"], pos, now, "reconcile_position_adopted"
                    )
                elif self.cfg.max_hold_s > 0 and now - (n["opened_ts"] or now) > self.cfg.max_hold_s:
                    self.db.audit("exec", "time_stop", {"node": n["node_id"]})
                    try:
                        self.broker.close_position(pos.ticket)
                    except Exception as e:
                        self.db.audit("exec", "time_stop_failed", {"err": repr(e)})
                continue
            # no live position: it closed (or never opened)
            try:
                ct = self.broker.closed_trade(cid, n["ticket"])
            except Exception:
                continue
            if ct:
                self.tree.on_closed(n["node_id"], ct.net_pnl, now)
                closed_nodes.append(n["node_id"])
            elif n["state"] == "SENDING":
                # Keep the node SENDING. The risk refresh below reserves its
                # planned risk and pauses it after the visibility grace period.
                self.db.audit("exec", "order_still_unconfirmed", {
                    "node": n["node_id"],
                    "client_id": cid,
                })
            elif n["state"] == "OPEN":
                self.db.audit("exec", "close_history_missing", {"node": n["node_id"]})

        known = {n["client_id"] for n in self.db.nodes() if n["client_id"]}
        for cid in tagged:
            if cid not in known:
                self.kill.trigger(Mode.PAUSE, "orphan_position")
                self.db.audit("exec", "orphan_position", {"cid": cid})
        self._refresh_live_risk(live, acct, now, pending_by_client)
        return closed_nodes

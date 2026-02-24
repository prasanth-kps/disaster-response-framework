"""
Fault-Tolerant Resource Management for the Disaster Response Framework.

Implements the continuous resource monitoring, fallback strategy activation,
and alert generation described in Section 3 of the paper.  The system:
  1. Monitors resource availability in real time.
  2. Detects shortages or demand surges automatically.
  3. Triggers predefined fallback strategies (redirecting from neighbouring zones).
  4. Emits colour-coded alerts for decision-maker dashboards.

Author: Penchala Siva Prasanth Kasa
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional


class AlertLevel(str, Enum):
    INFO     = 'INFO'
    WARNING  = 'WARNING'
    CRITICAL = 'CRITICAL'


class ResourceStatus(str, Enum):
    AVAILABLE  = 'Available'
    LOW        = 'Low'
    DEPLETED   = 'Depleted'
    REDIRECTED = 'Redirected'


@dataclass
class Alert:
    level:     AlertLevel
    resource:  str
    message:   str
    timestamp: str = field(default_factory=lambda: datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    resolved:  bool = False


@dataclass
class ResourceEntry:
    name:       str
    available:  int
    unit:       str
    deployed:   int = 0
    threshold_pct: float = 0.20   # alert when below 20 % of original capacity
    _original:  int = field(init=False)

    def __post_init__(self):
        self._original = self.available

    @property
    def utilisation(self) -> float:
        total = self._original
        return self.deployed / total if total > 0 else 0.0

    @property
    def remaining_pct(self) -> float:
        total = self._original
        return self.available / total if total > 0 else 0.0

    @property
    def status(self) -> ResourceStatus:
        if self.available <= 0:
            return ResourceStatus.DEPLETED
        if self.remaining_pct < self.threshold_pct:
            return ResourceStatus.LOW
        return ResourceStatus.AVAILABLE

    def deploy(self, amount: int) -> int:
        """Deploy up to *amount* units. Returns actually deployed quantity."""
        actual = min(amount, self.available)
        self.available  -= actual
        self.deployed   += actual
        return actual

    def replenish(self, amount: int) -> None:
        self.available = min(self.available + amount, self._original)

    def to_dict(self) -> dict:
        return {
            'name':          self.name,
            'available':     self.available,
            'deployed':      self.deployed,
            'unit':          self.unit,
            'utilisation':   round(self.utilisation * 100, 1),
            'remaining_pct': round(self.remaining_pct * 100, 1),
            'status':        self.status.value,
        }


class FaultTolerantResourceManager:
    """
    Central resource manager with built-in fault-tolerance logic.

    Lifecycle
    ---------
    1. Initialise with an inventory dict (name → {available, unit, deployed}).
    2. Call ``check_and_alert()`` periodically (or on each dashboard refresh) to
       detect issues and generate alerts.
    3. Call ``allocate()`` to deploy resources for a request; the manager
       automatically triggers fallback if the primary resource is depleted.
    4. Call ``simulate_demand_surge()`` to test fault-tolerance under pressure.
    """

    def __init__(self, inventory: Dict[str, dict]):
        self.resources: Dict[str, ResourceEntry] = {}
        self.alerts:    List[Alert]               = []
        self.fallback_log: List[str]              = []

        for name, cfg in inventory.items():
            self.resources[name] = ResourceEntry(
                name      = name,
                available = cfg['available'],
                unit      = cfg['unit'],
                deployed  = cfg.get('deployed', 0),
            )

    # ------------------------------------------------------------------
    # Monitoring
    # ------------------------------------------------------------------

    def check_and_alert(self) -> List[Alert]:
        """Inspect all resources and emit alerts for critical / low states."""
        new_alerts: List[Alert] = []

        for res in self.resources.values():
            if res.status == ResourceStatus.DEPLETED:
                alert = Alert(
                    level    = AlertLevel.CRITICAL,
                    resource = res.name,
                    message  = (
                        f"DEPLETED: {res.name} has been fully consumed. "
                        f"Activating fallback — redirecting from neighbouring zones."
                    ),
                )
                new_alerts.append(alert)
                self._activate_fallback(res.name)

            elif res.status == ResourceStatus.LOW:
                alert = Alert(
                    level    = AlertLevel.WARNING,
                    resource = res.name,
                    message  = (
                        f"LOW STOCK: {res.name} at {res.remaining_pct*100:.0f}% capacity "
                        f"({res.available} {res.unit} remaining). "
                        f"Consider pre-positioning additional supplies."
                    ),
                )
                new_alerts.append(alert)

        self.alerts.extend(new_alerts)
        return new_alerts

    # ------------------------------------------------------------------
    # Allocation
    # ------------------------------------------------------------------

    def allocate(
        self,
        resource_name: str,
        amount: int,
        request_id: int,
        priority: str = 'Medium',
    ) -> dict:
        """
        Attempt to allocate *amount* units to *request_id*.
        Falls back to the nearest available substitute if depleted.
        """
        if resource_name not in self.resources:
            return {'success': False, 'allocated': 0, 'fallback': False, 'reason': 'Unknown resource'}

        res = self.resources[resource_name]

        if res.available >= amount:
            deployed = res.deploy(amount)
            return {'success': True, 'allocated': deployed, 'fallback': False, 'resource': resource_name}

        # Primary resource insufficient — use partial + fallback
        partial  = res.deploy(res.available)
        shortfall = amount - partial

        fallback_name, fallback_qty = self._find_fallback(resource_name, shortfall)
        if fallback_name:
            self.fallback_log.append(
                f"[{datetime.now():%H:%M:%S}] Request #{request_id} ({priority}): "
                f"Redirected {fallback_qty} units from '{fallback_name}' "
                f"to cover '{resource_name}' shortfall."
            )
            return {
                'success':   True,
                'allocated': partial + fallback_qty,
                'fallback':  True,
                'primary':   resource_name,
                'fallback_source': fallback_name,
            }

        return {
            'success':   partial > 0,
            'allocated': partial,
            'fallback':  False,
            'reason':    'Insufficient resources across all zones',
        }

    def _find_fallback(self, original: str, needed: int) -> tuple[Optional[str], int]:
        """Return the best substitute resource and the quantity redirected."""
        substitutes = {
            'Medical Kits':       ['Rescue Personnel'],
            'Water Supply':       ['Food Packets'],
            'Food Packets':       ['Water Supply'],
            'Shelter Materials':  ['Emergency Vehicles'],
            'Emergency Vehicles': ['Rescue Personnel'],
            'Rescue Personnel':   ['Emergency Vehicles'],
        }
        candidates = substitutes.get(original, [])
        for name in candidates:
            if name in self.resources and self.resources[name].available >= needed:
                qty = self.resources[name].deploy(needed)
                return name, qty
        return None, 0

    def _activate_fallback(self, depleted_resource: str) -> None:
        """Log fallback activation for audit trail."""
        msg = (
            f"FALLBACK ACTIVATED for '{depleted_resource}' at "
            f"{datetime.now():%Y-%m-%d %H:%M:%S}. "
            f"Resources redirected from neighbouring zones."
        )
        self.fallback_log.append(msg)

    # ------------------------------------------------------------------
    # Simulation helpers
    # ------------------------------------------------------------------

    def simulate_demand_surge(self, multiplier: float = 2.0) -> List[Alert]:
        """
        Simulate a sudden demand surge by doubling deployment requirements.
        Returns the new alerts generated.
        """
        for res in self.resources.values():
            surge = int(res.available * 0.4 * multiplier)
            res.deploy(surge)
        return self.check_and_alert()

    def replenish_all(self, pct: float = 0.3) -> None:
        """Partially replenish all resources (simulates resupply convoy)."""
        for res in self.resources.values():
            amount = int(res._original * pct)
            res.replenish(amount)

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def get_status_report(self) -> dict:
        """Full status snapshot for the dashboard."""
        return {
            'resources':    [r.to_dict() for r in self.resources.values()],
            'alerts':       [
                {
                    'level':     a.level.value,
                    'resource':  a.resource,
                    'message':   a.message,
                    'timestamp': a.timestamp,
                    'resolved':  a.resolved,
                }
                for a in self.alerts[-20:]   # last 20 alerts
            ],
            'fallback_log': self.fallback_log[-10:],
            'summary': {
                'total_resources':   len(self.resources),
                'depleted_count':    sum(1 for r in self.resources.values()
                                        if r.status == ResourceStatus.DEPLETED),
                'low_count':         sum(1 for r in self.resources.values()
                                        if r.status == ResourceStatus.LOW),
                'critical_alerts':   sum(1 for a in self.alerts
                                        if a.level == AlertLevel.CRITICAL and not a.resolved),
                'total_deployed':    sum(r.deployed for r in self.resources.values()),
            },
        }

    def resolve_alert(self, resource_name: str) -> None:
        for alert in self.alerts:
            if alert.resource == resource_name:
                alert.resolved = True


def build_manager_from_inventory(inventory: dict) -> FaultTolerantResourceManager:
    """Convenience factory used by the Streamlit app."""
    return FaultTolerantResourceManager(inventory)

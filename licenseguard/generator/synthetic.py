"""Synthetic licensing-telemetry generator.

Builds a world of software customers over a 90-day window:

* ordinary customers on named-user, floating and node-locked licences;
* six benign *look-alike* personas that a naive detector would flag
  (multi-device user, travelling consultant, VPN user, CI/CD runner, VDI pool,
  shift team on a right-sized floating pool);
* six *abuse* personas (multi-city sharer, turn-taking sharer, VM clone family,
  trial recycler, feature unlocker with a tampered client, leaked key).

Every account carries a ground-truth ``persona`` and ``is_abuse`` label, used only
for evaluation. Identifiers are pseudonymised with the same functions the ingestion
gateway uses, so the stored data looks exactly like production telemetry.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from faker import Faker

from .. import catalog
from ..config import settings
from ..privacy import domain_ref_from_email, pseudonym, user_ref_from_email
from .geo import (CITIES, HOME_CITY_WEIGHTS, HOSTING_ASNS, ISP_ASNS, VPN_ASNS, VPN_EXIT_CITIES)

LOOKALIKE_PERSONAS = ["multi_device", "traveller", "vpn_user", "ci_runner", "vdi_pool", "shift_team"]
ABUSE_PERSONAS = ["multi_city_sharer", "turn_taking_sharer", "vm_clone_family", "trial_recycler",
                  "feature_unlocker", "leaked_key", "compliance_drift"]

def _default_start(days: int = 90) -> datetime:
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    raw = today - timedelta(days=days)
    return raw - timedelta(days=raw.weekday())   # align to Monday


DEFAULT_START = _default_start(90)

EVENT_KEYS = [
    "event_id", "ts", "event_type", "tenant_id", "product_id", "product_version", "license_id", "license_model",
    "account_id", "user_ref", "user_domain", "fp_hash", "fp_components_hash", "os", "is_vm", "vm_uuid_hash",
    "is_terminal_server", "is_container", "headless", "ip24", "asn", "asn_type", "city", "country", "lat", "lon",
    "is_vpn", "is_hosting", "session_id", "feature_code", "qty", "heartbeat_count", "payment_fp", "seq", "sig_ok",
    "sdk_checksum_ok", "debugger_detected", "consent_basis",
]
DEFAULT_DAYS = 90


def _h(*parts: object) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16]


@dataclass
class Device:
    fp_hash: str
    fp_components_hash: str
    os: str
    is_vm: bool = False
    vm_uuid_hash: str | None = None
    is_terminal_server: bool = False
    is_container: bool = False
    headless: bool = False
    seq: int = 0

    @property
    def key(self) -> str:
        return f"{self.fp_hash}:{self.vm_uuid_hash or '-'}"


@dataclass
class Net:
    ip24: str
    asn: int
    asn_type: str
    city: str

    @property
    def country(self) -> str:
        return CITIES[self.city][0]


@dataclass
class Person:
    email: str
    city: str
    home_net: Net
    devices: list[Device]
    profile: dict[str, float]
    user_ref: str = ""
    user_domain: str = ""

    def __post_init__(self) -> None:
        self.user_ref = user_ref_from_email(self.email)
        self.user_domain = domain_ref_from_email(self.email)


@dataclass
class Account:
    account_id: str
    name: str
    persona: str
    is_abuse: bool
    city: str
    industry: str
    domain: str
    license_id: str
    product_id: str
    license_model: str
    tier: str
    quantity: int
    office_net: Net
    payment_fp: str
    renewal_date: datetime
    people: list[Person] = field(default_factory=list)


class WorldGenerator:
    def __init__(self, n_accounts: int = 500, days: int = DEFAULT_DAYS, start: datetime = DEFAULT_START,
                 seed: int = 42) -> None:
        self.n_accounts = n_accounts
        self.days = days
        self.start = start
        self.as_of = start + timedelta(days=days)
        self.rng = np.random.default_rng(seed)
        self.fake = Faker()
        Faker.seed(seed)
        self.events: list[dict] = []
        self.accounts: list[Account] = []
        self.environments: list[dict] = []
        self._event_n = 0
        self._session_n = 0
        self._acct_n = 0
        self._activated: set[tuple[str, str]] = set()
        city_names = list(HOME_CITY_WEIGHTS)
        w = np.array([HOME_CITY_WEIGHTS[c] for c in city_names], dtype=float)
        self._cities, self._city_p = city_names, w / w.sum()

    # ------------------------------------------------------------------ helpers
    def _choice(self, seq, p=None):
        return seq[int(self.rng.choice(len(seq), p=p))]

    def _city(self) -> str:
        return self._choice(self._cities, self._city_p)

    def _ip24(self) -> str:
        a, b, c = self.rng.integers(11, 223), self.rng.integers(0, 255), self.rng.integers(0, 255)
        return f"{a}.{b}.{c}.0/24"

    def isp_net(self, city: str) -> Net:
        return Net(self._ip24(), int(self._choice(ISP_ASNS[CITIES[city][0]])), "isp", city)

    def corporate_net(self, city: str) -> Net:
        return Net(self._ip24(), int(self.rng.integers(130000, 140000)), "corporate", city)

    def vpn_net(self) -> Net:
        return Net(self._ip24(), int(self._choice(VPN_ASNS)), "vpn", self._choice(VPN_EXIT_CITIES))

    def hosting_net(self, city: str) -> Net:
        return Net(self._ip24(), HOSTING_ASNS.get(city, 16509), "hosting", city)

    def device(self, kind: str = "laptop", components: str | None = None, vm: bool = False,
               terminal_server: bool = False, container: bool = False) -> Device:
        comp = components or _h("hw", self.rng.random())
        os_name = {"laptop": "Windows 11 23H2", "desktop": "Windows 11 23H2", "mac": "macOS 15",
                   "tablet": "iPadOS 18", "server": "Windows Server 2022", "linux": "Ubuntu 22.04"}[kind]
        return Device(
            fp_hash=pseudonym(comp, prefix="fp_"), fp_components_hash=pseudonym("c" + comp, prefix="fc_"),
            os=os_name, is_vm=vm or terminal_server or container,
            vm_uuid_hash=pseudonym(_h("vm", self.rng.random()), prefix="vm_") if (vm or container) else None,
            is_terminal_server=terminal_server, is_container=container, headless=container)

    def profile(self, product_id: str, tier: str, alpha: float = 0.8, premium_bias: float = 0.0) -> dict:
        feats = catalog.all_features(product_id)
        entitled = catalog.entitled_features(product_id, tier)
        w = self.rng.dirichlet([alpha] * len(feats))
        prof = {}
        for f, x in zip(feats, w):
            if f in entitled:
                prof[f] = float(x)
            elif premium_bias > 0:
                prof[f] = float(x + premium_bias)
        s = sum(prof.values())
        return {k: v / s for k, v in prof.items()}

    def person(self, acct: Account, city: str | None = None, n_devices: int = 1, domain: str | None = None,
               profile: dict | None = None, device_kinds: list[str] | None = None) -> Person:
        city = city or acct.city
        first = self.fake.first_name().lower()
        last = self.fake.last_name().lower()
        email = f"{first}.{last}{self.rng.integers(1, 999)}@{domain or acct.domain}"
        kinds = device_kinds or (["laptop", "desktop", "mac"][:n_devices])
        devices = [self.device(k) for k in kinds]
        return Person(email=email, city=city, home_net=self.isp_net(city), devices=devices,
                      profile=profile or self.profile(acct.product_id, acct.tier))

    def new_account(self, persona: str, product_id: str, quantity: int, tier: str = "standard",
                    city: str | None = None, license_model: str | None = None,
                    industry: str | None = None) -> Account:
        self._acct_n += 1
        aid = f"acct_{self._acct_n:04d}"
        company = self.fake.company()
        slug = "".join(ch for ch in company.lower() if ch.isalnum())[:14] or "company"
        city = city or self._city()
        lm = license_model or catalog.PRODUCTS[product_id]["license_model"]
        industries = ["Architecture", "Automotive", "Aerospace", "Media", "Consulting",
                      "Education", "Manufacturing", "Energy", "Construction", "Defense / Aerospace"]
        ind = industry or self._choice(industries, p=[.12, .12, .08, .11, .12, .10, .14, .09, .08, .04])
        acct = Account(
            account_id=aid, name=company, persona=persona, is_abuse=persona in ABUSE_PERSONAS,
            city=city, industry=ind,
            domain=f"{slug}.com" if lm != "trial" else f"{slug}{self.rng.integers(10, 99)}.mail.test",
            license_id=f"lic_{self._acct_n:04d}", product_id=product_id, license_model=lm, tier=tier,
            quantity=quantity, office_net=self.corporate_net(city),
            payment_fp=pseudonym(_h("card", self.rng.random()), prefix="pay_"),
            renewal_date=self.as_of + timedelta(days=int(self.rng.integers(15, 365))),
        )
        self.accounts.append(acct)
        return acct

    # ------------------------------------------------------------------ emission
    def emit(self, acct: Account, event_type: str, ts: datetime, person: Person | None, dev: Device | None,
             net: Net | None, **extra) -> None:
        self._event_n += 1
        country, lat, lon, _ = CITIES[net.city] if net else (None, None, None, None)
        if dev:
            dev.seq += 1
        p_ver = {"cad-pro": "12.4.1", "sim-suite": "5.2.0", "render-node": "3.1.2"}.get(acct.product_id, "1.0.0")
        ev = {
            "event_id": f"e_{self._event_n:09d}", "ts": ts, "event_type": event_type,
            "tenant_id": settings.tenant_id, "product_id": acct.product_id, "product_version": p_ver,
            "license_id": acct.license_id, "license_model": acct.license_model, "account_id": acct.account_id,
            "user_ref": person.user_ref if person else None, "user_domain": person.user_domain if person else None,
            "fp_hash": dev.fp_hash if dev else None, "fp_components_hash": dev.fp_components_hash if dev else None,
            "os": dev.os if dev else None, "is_vm": dev.is_vm if dev else False,
            "vm_uuid_hash": dev.vm_uuid_hash if dev else None,
            "is_terminal_server": dev.is_terminal_server if dev else False,
            "is_container": dev.is_container if dev else False, "headless": dev.headless if dev else False,
            "ip24": net.ip24 if net else None, "asn": net.asn if net else None,
            "asn_type": net.asn_type if net else None, "city": net.city if net else None, "country": country,
            "lat": lat, "lon": lon, "is_vpn": bool(net and net.asn_type == "vpn"),
            "is_hosting": bool(net and net.asn_type == "hosting"), "session_id": None, "feature_code": None,
            "qty": None, "heartbeat_count": None, "payment_fp": None, "seq": dev.seq if dev else 0,
            "sig_ok": True, "sdk_checksum_ok": True, "debugger_detected": False, "consent_basis": "contract",
        }
        ev.update(extra)
        # store rows as tuples (much smaller than dicts for ~1M events)
        self.events.append(tuple(ev[k] for k in EVENT_KEYS))

    def session(self, acct: Account, person: Person, dev: Device, net: Net, start: datetime, minutes: float,
                heartbeat: bool = True, checksum_ok: bool = True, n_features: int | None = None) -> None:
        if (acct.license_id, dev.key) not in self._activated:
            self._activated.add((acct.license_id, dev.key))
            # Devices first seen in the first two days were activated before the window opened.
            if start >= self.start + timedelta(days=2) or acct.license_model == "trial":
                self.emit(acct, "license.activate", start - timedelta(minutes=2), person, dev, net,
                          sdk_checksum_ok=checksum_ok)
        self._session_n += 1
        sid = f"s_{self._session_n:08d}"
        end = start + timedelta(minutes=float(minutes))
        self.emit(acct, "session.start", start, person, dev, net, session_id=sid, sdk_checksum_ok=checksum_ok)
        feats = list(person.profile)
        probs = np.array([person.profile[f] for f in feats])
        k = n_features or int(self.rng.integers(2, 4))
        for f in self.rng.choice(len(feats), size=min(k, len(feats)), replace=False, p=probs):
            t = start + timedelta(minutes=float(self.rng.uniform(1, max(2.0, minutes - 1))))
            self.emit(acct, "feature.use", t, person, dev, net, session_id=sid, feature_code=feats[int(f)],
                      qty=round(float(self.rng.uniform(0.2, 1.0) * minutes / 60), 2), sdk_checksum_ok=checksum_ok)
        hb = int(minutes // 10) if heartbeat else 0
        self.emit(acct, "session.end", end, person, dev, net, session_id=sid, heartbeat_count=hb,
                  sdk_checksum_ok=checksum_ok)

    def local_to_utc(self, day: datetime, local_hour: float, city: str) -> datetime:
        return day + timedelta(hours=local_hour - CITIES[city][3])

    def workdays(self, from_day: int = 0, to_day: int | None = None, weekends: bool = False):
        for d in range(from_day, to_day if to_day is not None else self.days):
            day = self.start + timedelta(days=d)
            if weekends or day.weekday() < 5:
                yield d, day

    def day_plan(self, p_work: float = 0.86) -> list[tuple[float, float]]:
        """Return a list of (local start hour, minutes) for an ordinary office day."""
        if self.rng.random() > p_work:
            return []
        s1 = float(np.clip(self.rng.normal(9.4, 0.6), 7.5, 11.5))
        d1 = float(self.rng.uniform(140, 250))
        plan = [(s1, d1)]
        if self.rng.random() < 0.8:
            s2 = s1 + d1 / 60 + float(self.rng.uniform(0.6, 1.3))
            plan.append((s2, float(self.rng.uniform(100, 210))))
        return plan

    def ordinary_user_days(self, acct: Account, p: Person, from_day: int = 0, to_day: int | None = None,
                           office_share: float = 0.7, p_work: float = 0.86) -> None:
        for _, day in self.workdays(from_day, to_day):
            plan = self.day_plan(p_work)
            if not plan:
                continue
            net = acct.office_net if (self.rng.random() < office_share and p.city == acct.city) else p.home_net
            for s, m in plan:
                dev = p.devices[0] if (len(p.devices) == 1 or self.rng.random() < 0.7) else \
                    p.devices[int(self.rng.integers(1, len(p.devices)))]
                self.session(acct, p, dev, net, self.local_to_utc(day, s, p.city), m)

    # ------------------------------------------------------------------ ordinary customers
    def normal_named(self, persona: str = "normal") -> Account:
        seats = int(self._choice([1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24],
                                 p=[.15, .15, .14, .12, .10, .09, .08, .06, .05, .04, .02]))
        tier = "premium" if self.rng.random() < 0.3 else "standard"
        acct = self.new_account(persona, "cad-pro", seats, tier)
        active = max(1, int(round(seats * self.rng.uniform(0.6, 1.0))))
        for _ in range(active):
            p = self.person(acct, n_devices=1 if self.rng.random() < 0.6 else 2)
            acct.people.append(p)
            self.ordinary_user_days(acct, p)
        return acct

    def _floating_sessions(self, acct: Account, plan: list[tuple[Person, Device, Net, datetime, float]],
                           cap: int, enforce: bool = True) -> None:
        """Replay checkout requests in time order against a concurrency cap."""
        active: list[datetime] = []
        for person, dev, net, start, minutes in sorted(plan, key=lambda x: x[3]):
            active = [e for e in active if e > start]
            if enforce and len(active) >= cap:
                self.emit(acct, "checkout.denied", start, person, dev, net)
                continue
            end = start + timedelta(minutes=minutes)
            active.append(end)
            self.session(acct, person, dev, net, start, minutes)

    def normal_floating(self, persona: str = "normal") -> Account:
        cap = int(self._choice([2, 3, 4, 5, 6, 8, 10, 16], p=[.14, .18, .19, .15, .12, .10, .08, .04]))
        acct = self.new_account(persona, "sim-suite", cap, "premium" if self.rng.random() < 0.3 else "standard")
        hi = 1.1 if cap <= 3 else 1.25
        team = max(1, int(round(cap * self.rng.uniform(0.75, hi))))
        acct.people = [self.person(acct) for _ in range(team)]
        plan = []
        for _, day in self.workdays():
            for p in acct.people:
                net = acct.office_net if self.rng.random() < 0.75 else p.home_net
                for s, m in self.day_plan(0.78):
                    jitter = float(self.rng.normal(0, 0.75))
                    plan.append((p, p.devices[0], net, self.local_to_utc(day, max(6.5, s + jitter), p.city), m))
        self._floating_sessions(acct, plan, cap)
        return acct

    def _render_jobs(self, acct: Account, operator: Person, nodes: list[Device], per_day: tuple[int, int] = (1, 3),
                     from_day: int = 0) -> None:
        for _, day in self.workdays(from_day, weekends=True):
            for dev in nodes:
                for _ in range(int(self.rng.integers(per_day[0], per_day[1] + 1))):
                    hour = float(self.rng.uniform(0, 23))
                    self.session(acct, operator, dev, acct.office_net, day + timedelta(hours=hour),
                                 float(self.rng.uniform(30, 120)), n_features=1)

    def normal_node(self, persona: str = "normal") -> Account:
        nodes = int(self._choice([1, 2, 3, 4, 6, 8], p=[.2, .25, .2, .15, .12, .08]))
        acct = self.new_account(persona, "render-node", nodes, "standard")
        op = self.person(acct)
        acct.people = [op]
        machines = [self.device("server", vm=self.rng.random() < 0.5) for _ in range(nodes)]
        self._render_jobs(acct, op, machines)
        return acct

    # ------------------------------------------------------------------ benign look-alikes
    def multi_device(self) -> Account:
        acct = self.new_account("multi_device", "cad-pro", int(self.rng.integers(1, 3)))
        main = self.person(acct, device_kinds=["laptop", "desktop", "tablet"])
        acct.people = [main]
        for _, day in self.workdays():
            for i, (s, m) in enumerate(self.day_plan(0.9)):
                dev = main.devices[0] if i == 0 else main.devices[1]
                net = acct.office_net if i == 1 else main.home_net
                self.session(acct, main, dev, net, self.local_to_utc(day, s, main.city), m)
            if self.rng.random() < 0.35:  # evening check on the tablet
                self.session(acct, main, main.devices[2], main.home_net,
                             self.local_to_utc(day, float(self.rng.uniform(19.5, 21.0)), main.city),
                             float(self.rng.uniform(20, 45)))
        for _ in range(acct.quantity - 1):
            p = self.person(acct)
            acct.people.append(p)
            self.ordinary_user_days(acct, p)
        return acct

    def traveller(self) -> Account:
        acct = self.new_account("traveller", "cad-pro", 1, "premium", city="Mumbai")
        p = self.person(acct)
        acct.people = [p]
        route = ["Mumbai", "Delhi", "Bengaluru", "Dubai", "Singapore", "Hyderabad", "Chennai"]
        city, hotel = acct.city, p.home_net
        for d, day in self.workdays():
            if day.weekday() == 0 and d > 0:           # fly out on Monday morning
                city = self._choice(route)
                hotel = self.isp_net(city) if city != acct.city else p.home_net
                plan = [(15.0, float(self.rng.uniform(120, 200)))]
            else:
                plan = self.day_plan(0.92)
            for s, m in plan:
                self.session(acct, p, p.devices[0], hotel, self.local_to_utc(day, s, city), m)
        return acct

    def vpn_user(self) -> Account:
        acct = self.new_account("vpn_user", "cad-pro", int(self.rng.integers(2, 5)))
        for _ in range(acct.quantity):
            p = self.person(acct)
            acct.people.append(p)
            vpn = self.vpn_net()
            for _, day in self.workdays():
                for s, m in self.day_plan():
                    net = vpn if self.rng.random() < 0.45 else (acct.office_net if self.rng.random() < 0.6
                                                                else p.home_net)
                    self.session(acct, p, p.devices[0], net, self.local_to_utc(day, s, p.city), m)
        return acct

    def ci_runner(self) -> Account:
        acct = self.new_account("ci_runner", "cad-pro", int(self.rng.integers(3, 6)))
        for _ in range(acct.quantity - 1):
            p = self.person(acct)
            acct.people.append(p)
            self.ordinary_user_days(acct, p)
        bot = Person(email=f"ci-bot@{acct.domain}", city="Mumbai", home_net=self.hosting_net("Mumbai"),
                     devices=[], profile={"core.modeling": 0.5, "sim.basic": 0.5})
        acct.people.append(bot)
        for d in range(self.days):
            day = self.start + timedelta(days=d)
            for hour in range(0, 24, int(self.rng.integers(2, 4))):
                container = self.device("linux", container=True)
                self.session(acct, bot, container, bot.home_net, day + timedelta(hours=hour + float(self.rng.uniform(0, 0.5))),
                             float(self.rng.uniform(6, 25)), n_features=1)
        if self.rng.random() < 0.5:
            self.environments.append({"account_id": acct.account_id, "env_type": "ci",
                                      "note": "Declared CI/CD build runners"})
        return acct

    def vdi_pool(self) -> Account:
        acct = self.new_account("vdi_pool", "cad-pro", int(self.rng.integers(12, 26)))
        servers = [self.device("server", terminal_server=True) for _ in range(int(self.rng.integers(2, 4)))]
        for _ in range(acct.quantity):
            p = self.person(acct)
            p.devices = servers
            acct.people.append(p)
            for _, day in self.workdays():
                for s, m in self.day_plan():
                    self.session(acct, p, servers[int(self.rng.integers(0, len(servers)))], acct.office_net,
                                 self.local_to_utc(day, s, p.city), m)
        if self.rng.random() < 0.5:
            self.environments.append({"account_id": acct.account_id, "env_type": "vdi",
                                      "note": "Citrix virtual desktop farm"})
        return acct

    def shift_team(self) -> Account:
        cap = int(self.rng.integers(8, 13))
        acct = self.new_account("shift_team", "sim-suite", cap, "premium")
        acct.people = [self.person(acct) for _ in range(int(cap * 1.8))]
        half = len(acct.people) // 2
        plan = []
        for _, day in self.workdays():
            for i, p in enumerate(acct.people):
                if self.rng.random() > 0.85:
                    continue
                s = 6.0 if i < half else 14.0
                plan.append((p, p.devices[0], acct.office_net,
                             self.local_to_utc(day, s + float(self.rng.uniform(0, 0.4)), p.city),
                             float(self.rng.uniform(380, 450))))
        self._floating_sessions(acct, plan, cap)
        return acct

    # ------------------------------------------------------------------ abuse personas
    def multi_city_sharer(self) -> Account:
        seats = int(self.rng.integers(3, 7))
        acct = self.new_account("multi_city_sharer", "cad-pro", seats, city=self._choice(["Pune", "Mumbai", "Delhi"]))
        owners = [self.person(acct) for _ in range(seats)]
        acct.people = owners
        for o in owners:
            self.ordinary_user_days(acct, o)
        other_cities = [c for c in CITIES if CITIES[c][0] == "IN" and c != acct.city] + ["Dubai", "Singapore"]
        for owner in owners[: int(self.rng.integers(2, min(4, seats) + 1))]:
            for j in range(int(self.rng.integers(2, 5))):
                friend = self.person(acct, city=self._choice(other_cities))
                friend.email, friend.user_ref, friend.user_domain = owner.email, owner.user_ref, owner.user_domain
                acct.people.append(friend)
                self.ordinary_user_days(acct, friend, from_day=int(j * self.rng.uniform(8, 16)), office_share=0)
        return acct

    def turn_taking_sharer(self) -> Account:
        seats = int(self.rng.integers(2, 5))
        acct = self.new_account("turn_taking_sharer", "cad-pro", seats, "premium")
        owners = [self.person(acct) for _ in range(seats)]
        acct.people = list(owners)
        for o in owners[1:]:
            self.ordinary_user_days(acct, o)
        shared = owners[0]
        crew = [shared] + [self.person(acct, profile=self.profile("cad-pro", "premium", alpha=0.35))
                           for _ in range(int(self.rng.integers(3, 5)))]
        for c in crew[1:]:
            c.email, c.user_ref, c.user_domain = shared.email, shared.user_ref, shared.user_domain
            acct.people.append(c)
        block = 16.5 / len(crew)
        for _, day in self.workdays():
            t = self.local_to_utc(day, 6.0 + float(self.rng.uniform(0, 0.3)), acct.city)
            for c in crew:
                minutes = block * 60 - float(self.rng.uniform(5, 20))
                self.session(acct, c, c.devices[0], acct.office_net, t, minutes)
                t = t + timedelta(minutes=minutes + float(self.rng.uniform(1, 4)))
        return acct

    def vm_clone_family(self) -> Account:
        nodes = int(self.rng.integers(2, 5))
        acct = self.new_account("vm_clone_family", "render-node", nodes)
        op = self.person(acct)
        acct.people = [op]
        golden = _h("golden", self.rng.random())
        clones = []
        for _ in range(int(self.rng.integers(10, 21))):
            dev = self.device("server", components=golden, vm=True)
            clones.append(dev)
        start_offsets = sorted(self.rng.integers(0, 10, size=len(clones)))
        for dev, off in zip(clones, start_offsets):
            self._render_jobs(acct, op, [dev], from_day=int(off))
        return acct

    def trial_recycler(self, farm_size: int) -> list[Account]:
        laptop_components = _h("farm-laptop", self.rng.random())
        card = pseudonym(_h("farm-card", self.rng.random()), prefix="pay_")
        home_city = self._city()
        home = self.isp_net(home_city)
        out, day0 = [], int(self.rng.integers(0, 6))
        for _ in range(farm_size):
            acct = self.new_account("trial_recycler", "cad-pro", 1, "premium", city=home_city, license_model="trial")
            acct.payment_fp = card
            p = self.person(acct, profile=self.profile("cad-pro", "premium"))
            p.devices = [self.device("laptop", components=laptop_components)]
            p.home_net = home
            acct.people = [p]
            self._trial_days(acct, p, day0)
            out.append(acct)
            day0 += catalog.TRIAL["days"] + int(self.rng.integers(0, 3))
            if day0 >= self.days:
                break
        return out

    def _trial_days(self, acct: Account, p: Person, day0: int) -> None:
        start = self.start + timedelta(days=day0, hours=8)
        self.emit(acct, "trial.start", start, p, p.devices[0], p.home_net, payment_fp=acct.payment_fp)
        for d, day in self.workdays(day0, min(self.days, day0 + catalog.TRIAL["days"])):
            for s, m in self.day_plan(0.75):
                self.session(acct, p, p.devices[0], p.home_net, self.local_to_utc(day, s, p.city), m)

    def benign_trial(self) -> Account:
        acct = self.new_account("benign_trial", "cad-pro", 1, "premium", license_model="trial")
        p = self.person(acct)
        acct.people = [p]
        self._trial_days(acct, p, int(self.rng.integers(0, self.days - catalog.TRIAL["days"])))
        return acct

    def feature_unlocker(self) -> Account:
        seats = int(self.rng.integers(2, 6))
        acct = self.new_account("feature_unlocker", "cad-pro", seats, "standard")
        for _ in range(seats):
            p = self.person(acct, profile=self.profile("cad-pro", "standard", premium_bias=0.35))
            acct.people.append(p)
            for _, day in self.workdays():
                net = acct.office_net if self.rng.random() < 0.7 else p.home_net
                for s, m in self.day_plan():
                    self.session(acct, p, p.devices[0], net, self.local_to_utc(day, s, p.city), m,
                                 heartbeat=self.rng.random() < 0.3, checksum_ok=self.rng.random() < 0.2)
        return acct

    def leaked_key(self) -> Account:
        seats = int(self.rng.integers(3, 6))
        acct = self.new_account("leaked_key", "cad-pro", seats)
        for _ in range(seats):
            p = self.person(acct)
            acct.people.append(p)
            self.ordinary_user_days(acct, p)
        leak_cities = ["Jakarta", "Dubai", "Delhi", "Kolkata", "Sao Paulo", "Ahmedabad", "Chennai"]
        for _ in range(int(self.rng.integers(16, 23))):
            org = self.fake.company()
            dom = "".join(ch for ch in org.lower() if ch.isalnum())[:12] + ".net"
            p = self.person(acct, city=self._choice(leak_cities), domain=dom)
            acct.people.append(p)
            from_day = int(self.rng.integers(20, 60))
            for _, day in self.workdays(from_day):
                if self.rng.random() < 0.45:
                    for s, m in self.day_plan(1.0)[:1]:
                        self.session(acct, p, p.devices[0], p.home_net, self.local_to_utc(day, s, p.city), m)
        return acct

    def benign_academic(self) -> Account:
        seats = int(self.rng.integers(3, 9))
        acct = self.new_account("benign_academic", "cad-pro", seats, "academic", industry="Education")
        for _ in range(max(2, int(round(seats * 0.8)))):
            p = self.person(acct, domain=acct.domain.replace(".com", ".edu"))
            acct.people.append(p)
            self.ordinary_user_days(acct, p, office_share=0.0, p_work=0.65)
        return acct

    def compliance_drift(self) -> Account:
        seats = int(self.rng.integers(3, 8))
        acct = self.new_account("compliance_drift", "cad-pro", seats, "academic", industry="Education")
        for _ in range(seats):
            p = self.person(acct)
            acct.people.append(p)
            for _, day in self.workdays():
                for s, m in self.day_plan(0.95):
                    self.session(acct, p, p.devices[0], acct.office_net, self.local_to_utc(day, s, p.city), m)
        return acct

    # ------------------------------------------------------------------ world
    def persona_counts(self) -> dict[str, int]:
        scale = self.n_accounts / 500
        c = lambda x: max(2, int(round(x * scale)))  # noqa: E731
        counts = {p: c(8) for p in LOOKALIKE_PERSONAS}
        counts.update({"multi_city_sharer": c(8), "turn_taking_sharer": c(8), "vm_clone_family": c(6),
                       "feature_unlocker": c(6), "leaked_key": c(4), "compliance_drift": c(6),
                       "trial_farms": max(1, int(round(2 * scale))), "benign_trial": c(20),
                       "benign_academic": c(8)})
        return counts

    def build(self) -> "World":
        counts = self.persona_counts()
        for persona in LOOKALIKE_PERSONAS + ["multi_city_sharer", "turn_taking_sharer", "vm_clone_family",
                                             "feature_unlocker", "leaked_key", "compliance_drift",
                                             "benign_trial", "benign_academic"]:
            for _ in range(counts[persona]):
                getattr(self, persona)()
        for _ in range(counts["trial_farms"]):
            self.trial_recycler(farm_size=5)
        remaining = max(0, self.n_accounts - len(self.accounts))
        for _ in range(remaining):
            r = self.rng.random()
            if r < 0.6:
                self.normal_named()
            elif r < 0.85:
                self.normal_floating()
            else:
                self.normal_node()
        return World(self)


class World:
    """Tabular output of the generator."""

    def __init__(self, gen: WorldGenerator) -> None:
        self.as_of = gen.as_of
        self.start = gen.start
        self.accounts = pd.DataFrame([{
            "account_id": a.account_id, "name": a.name, "industry": a.industry,
            "size_band": "1-5" if a.quantity <= 5 else ("6-20" if a.quantity <= 20 else "21+"),
            "country": CITIES[a.city][0], "city": a.city,
            "arr": catalog.annual_price(a.product_id, a.tier, a.quantity),
            "renewal_date": a.renewal_date, "email_domain_ref": domain_ref_from_email(a.domain),
            "persona": a.persona, "is_abuse": a.is_abuse,
        } for a in gen.accounts])
        self.licenses = pd.DataFrame([{
            "license_id": a.license_id, "account_id": a.account_id, "product_id": a.product_id,
            "license_model": a.license_model, "tier": a.tier, "quantity": a.quantity,
            "term_end": (gen.start + timedelta(days=int(math.ceil(gen.days * 0.1)) + catalog.TRIAL["days"]))
            if a.license_model == "trial" else a.renewal_date,
        } for a in gen.accounts])
        self.events = pd.DataFrame.from_records(gen.events, columns=EVENT_KEYS).sort_values("ts") \
            .reset_index(drop=True)
        gen.events.clear()
        self.environments = pd.DataFrame(gen.environments, columns=["account_id", "env_type", "note"])


def generate_world(n_accounts: int = 500, days: int = DEFAULT_DAYS, seed: int = 42,
                   start: datetime = DEFAULT_START) -> World:
    return WorldGenerator(n_accounts=n_accounts, days=days, seed=seed, start=start).build()

import math
import os
from typing import List, Dict, Any, Tuple
import numpy as np
from .models import Member, TripPin, NegotiateRequest
from .sample_data import CURATED_PLAYLIST_FALLBACKS

DAYS_OF_WEEK = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


# --- Spatial Math Utilities ---
def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlng = math.radians(lng2 - lng1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlng / 2) ** 2
    )
    return 2 * R * math.asin(math.sqrt(a))


def total_route_km(pins: List[Dict[str, Any]]) -> float:
    if len(pins) < 2:
        return 0.0
    return sum(
        haversine_km(pins[i]["lat"], pins[i]["lng"], pins[i + 1]["lat"], pins[i + 1]["lng"])
        for i in range(len(pins) - 1)
    )


def two_opt_order(pins: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deterministic 2-opt route optimizer to eliminate backtracking."""
    if len(pins) <= 2:
        return pins
    best = list(pins)
    improved = True
    while improved:
        improved = False
        for i in range(1, len(best) - 1):
            for j in range(i + 1, len(best)):
                candidate = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                if total_route_km(candidate) < total_route_km(best) - 1e-4:
                    best = candidate
                    improved = True
    return best


def kmeans_geo_cluster(pins: List[Dict[str, Any]], k: int) -> Dict[int, List[Dict[str, Any]]]:
    """Deterministic K-Means clustering on (lat, lng) coordinates."""
    if not pins:
        return {i: [] for i in range(k)}
    k = min(k, len(pins))
    coords = np.array([[p["lat"], p["lng"]] for p in pins], dtype=float)

    # Deterministic spread-out initialization (farthest-point seeding)
    centroids = [coords[0]]
    while len(centroids) < k:
        dists = np.array([min(np.linalg.norm(c - ct) for ct in centroids) for c in coords])
        centroids.append(coords[int(np.argmax(dists))])
    centroids = np.array(centroids)

    labels = np.zeros(len(pins), dtype=int)
    for _ in range(25):
        new_labels = np.array([
            int(np.argmin([np.linalg.norm(c - ct) for ct in centroids]))
            for c in coords
        ])
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for idx in range(k):
            pts = coords[labels == idx]
            if len(pts) > 0:
                centroids[idx] = pts.mean(axis=0)

    clusters: Dict[int, List[Dict[str, Any]]] = {i: [] for i in range(k)}
    for pin, lbl in zip(pins, labels):
        clusters[int(lbl)].append(pin)
    return clusters


# --- Lightweight Local Vector Engine (Cosine Similarity over Vibe Vocabulary) ---
class LocalVectorRAG:
    def __init__(self, curated_places: List[Dict[str, Any]]):
        self.places = curated_places
        vocab = set()
        for p in curated_places:
            vocab.update(p.get("vibe_tags", []))
            vocab.update(p.get("dietary_tags", []))
            vocab.add(p.get("category", ""))
        self.vocab = sorted(vocab)
        self.index = {word: i for i, word in enumerate(self.vocab)}

    def embed(self, tokens: List[str]) -> np.ndarray:
        vec = np.zeros(len(self.vocab), dtype=float)
        for t in tokens:
            t_low = t.lower().strip()
            if t_low in self.index:
                vec[self.index[t_low]] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def search_compromise(
        self,
        center_lat: float,
        center_lng: float,
        members: List[Member],
        exclude_ids: set,
        max_radius_km: float = 8.0,
        max_price_tier: int = 2,
    ) -> List[Dict[str, Any]]:
        # Build blended group preference vector
        group_tokens: List[str] = []
        required_diets = set()
        for m in members:
            group_tokens.extend(m.vibe_preferences)
            for d in m.dietary:
                if d in ("vegan", "vegetarian"):
                    required_diets.add(d)

        group_vec = self.embed(group_tokens)
        scored = []
        for p in self.places:
            if p["pin_id"] in exclude_ids:
                continue
            dist = haversine_km(center_lat, center_lng, p["lat"], p["lng"])
            if dist > max_radius_km:
                continue
            if p["price_tier"] > max_price_tier:
                continue
            if required_diets and not required_diets.issubset(set(p.get("dietary_tags", []))):
                continue

            p_vec = self.embed(p.get("vibe_tags", []) + p.get("dietary_tags", []))
            sim = float(np.dot(group_vec, p_vec))
            scored.append((sim - 0.03 * dist, dist, p))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, dist, p in scored[:2]:
            item = dict(p)
            item["rag_similarity"] = round(max(0.0, score), 2)
            item["distance_from_cluster_km"] = round(dist, 2)
            results.append(item)
        return results


# --- 4-Node Stateful Group Negotiator Pipeline ---
class GroupNegotiatorGraph:
    def __init__(self):
        self.rag = LocalVectorRAG(CURATED_PLAYLIST_FALLBACKS)

    def node_1_profile_conflicts(self, state: Dict[str, Any]) -> Dict[str, Any]:
        members: List[Member] = state["members"]
        pins: List[TripPin] = state["pins"]
        min_budget = min(m.budget_tier for m in members)
        strict_diets = {d for m in members for d in m.dietary if d in ("vegan", "vegetarian")}

        conflicts = []
        scored_pins = []
        dropped_pins = []

        for pin in pins:
            p = pin.model_dump()
            upvotes = len(pin.upvotes)
            vetoes = len(pin.vetoes)
            issues = []

            if vetoes > 0:
                issues.append(f"Vetoed by {', '.join(pin.vetoes)}")
            if pin.price_tier > min_budget + 1:
                issues.append(f"Price tier {pin.price_tier} exceeds group minimum budget ({min_budget})")
            if pin.category in ("restaurant", "cafe") and strict_diets:
                missing = strict_diets - set(pin.dietary_tags)
                if missing:
                    issues.append(f"Missing {', '.join(missing)} options")

            consensus_score = (upvotes * 2.0) - (vetoes * 3.5) - (0.5 * len(issues))
            p["consensus_score"] = round(consensus_score, 2)
            p["issues"] = issues

            if vetoes > 0 or (pin.category == "restaurant" and "Missing vegan options" in " ".join(issues)):
                conflicts.append(f"{pin.name}: {'; '.join(issues)}")
                dropped_pins.append(p)
            else:
                if issues:
                    conflicts.append(f"{pin.name} (flagged): {'; '.join(issues)}")
                scored_pins.append(p)

        state["conflicts"] = conflicts
        state["active_pins"] = scored_pins
        state["dropped_pins"] = dropped_pins
        state["min_budget"] = min_budget
        return state

    def node_2_cluster_and_route(self, state: Dict[str, Any]) -> Dict[str, Any]:
        num_days = state["num_days"]
        start_day = state["start_day_of_week"]
        start_idx = DAYS_OF_WEEK.index(start_day) if start_day in DAYS_OF_WEEK else 4

        raw_clusters = kmeans_geo_cluster(state["active_pins"], num_days)
        day_clusters = {}
        for day_i in range(num_days):
            dow = DAYS_OF_WEEK[(start_idx + day_i) % 7]
            pins = raw_clusters.get(day_i, [])
            # Filter out places closed on this day of week
            open_pins = [p for p in pins if dow not in p.get("closed_days", [])]
            ordered = two_opt_order(open_pins)
            day_clusters[day_i + 1] = {
                "day_number": day_i + 1,
                "day_of_week": dow,
                "stops": ordered,
                "route_km": round(total_route_km(ordered), 2),
            }
        state["day_clusters"] = day_clusters
        return state

    def node_3_rag_compromise(self, state: Dict[str, Any]) -> Dict[str, Any]:
        members: List[Member] = state["members"]
        min_budget = state["min_budget"]
        used_ids = {p["pin_id"] for p in state["active_pins"]}
        rag_additions = []

        for day_num, cluster in state["day_clusters"].items():
            stops = cluster["stops"]
            if not stops:
                continue
            has_food = any(s["category"] in ("restaurant", "cafe") for s in stops)
            # If a day has < 3 stops or lacks an inclusive food stop, trigger hybrid RAG
            if len(stops) < 3 or not has_food:
                avg_lat = sum(s["lat"] for s in stops) / len(stops)
                avg_lng = sum(s["lng"] for s in stops) / len(stops)
                matches = self.rag.search_compromise(
                    center_lat=avg_lat,
                    center_lng=avg_lng,
                    members=members,
                    exclude_ids=used_ids,
                    max_radius_km=8.0,
                    max_price_tier=min(2, min_budget + 1),
                )
                if matches:
                    best = matches[0]
                    best["is_rag_compromise"] = True
                    best["consensus_score"] = 4.5
                    best["issues"] = []
                    stops.append(best)
                    cluster["stops"] = two_opt_order(stops)
                    cluster["route_km"] = round(total_route_km(cluster["stops"]), 2)
                    used_ids.add(best["pin_id"])
                    rag_additions.append({
                        "day": day_num,
                        "place": best["name"],
                        "reason": f"Added via Hybrid RAG ({best['distance_from_cluster_km']} km from cluster) to balance budget & dietary needs."
                    })

        state["rag_additions"] = rag_additions
        return state

    def node_4_synthesize(self, state: Dict[str, Any]) -> Dict[str, Any]:
        itinerary_days = []
        time_slots = ["10:00 AM", "1:00 PM", "4:00 PM", "7:00 PM"]

        for day_num, cluster in state["day_clusters"].items():
            formatted_stops = []
            for idx, s in enumerate(cluster["stops"]):
                slot = time_slots[idx] if idx < len(time_slots) else "8:30 PM"
                if s.get("is_rag_compromise"):
                    rationale = (
                        f"AI Compromise Pick from Eighty Days Curated Playlists — "
                        f"fits everyone's dietary needs & budget within {s.get('distance_from_cluster_km', 1.0)} km."
                    )
                else:
                    upvoters = ", ".join(u.title() for u in s.get("upvotes", [])) or s["added_by"].title()
                    rationale = (
                        f"Pinned by {s['added_by'].title()} (backed by {upvoters}). "
                        f"Grouped in {s['area']} to avoid cross-city backtracking."
                    )
                formatted_stops.append({
                    "time": slot,
                    "pin_id": s["pin_id"],
                    "name": s["name"],
                    "area": s["area"],
                    "category": s["category"],
                    "price_tier": s["price_tier"],
                    "lat": s["lat"],
                    "lng": s["lng"],
                    "is_rag_compromise": s.get("is_rag_compromise", False),
                    "rationale": rationale,
                })

            itinerary_days.append({
                "day": day_num,
                "day_of_week": cluster["day_of_week"],
                "total_route_km": cluster["route_km"],
                "stops": formatted_stops,
            })

        state["final_itinerary"] = {
            "trip_id": state["trip_id"],
            "summary": (
                f"Negotiated a {state['num_days']}-day route for {len(state['members'])} travelers. "
                f"Resolved {len(state['conflicts'])} conflict(s) and added {len(state['rag_additions'])} RAG compromise spot(s)."
            ),
            "conflicts_resolved": state["conflicts"],
            "dropped_pins": [{"name": d["name"], "issues": d["issues"]} for d in state["dropped_pins"]],
            "rag_additions": state["rag_additions"],
            "days": itinerary_days,
        }
        return state

    def run(self, req: NegotiateRequest) -> Dict[str, Any]:
        state: Dict[str, Any] = {
            "trip_id": req.trip_id,
            "num_days": req.num_days,
            "start_day_of_week": req.start_day_of_week,
            "members": req.members,
            "pins": req.pins,
        }
        state = self.node_1_profile_conflicts(state)
        state = self.node_2_cluster_and_route(state)
        state = self.node_3_rag_compromise(state)
        state = self.node_4_synthesize(state)
        return state["final_itinerary"]

    def renegotiate(self, instruction: str, req: NegotiateRequest) -> Dict[str, Any]:
        """Stateful conversational re-negotiation handler."""
        text = instruction.lower()
        updated_req = req.model_copy(deep=True)

        if "budget" in text or "cheap" in text or "expensive" in text:
            for m in updated_req.members:
                m.budget_tier = 1
        if "vegan" in text:
            if "vegan" not in updated_req.members[0].dietary:
                updated_req.members[0].dietary.append("vegan")
        if "relaxed" in text or "less packed" in text or "fewer" in text:
            # Keep only top consensus pins
            updated_req.pins = sorted(
                updated_req.pins,
                key=lambda p: len(p.upvotes) - len(p.vetoes),
                reverse=True
            )[: max(3, len(updated_req.pins) - 2)]

        result = self.run(updated_req)
        result["renegotiation_note"] = f"Applied instruction: '{instruction}'"
        return result

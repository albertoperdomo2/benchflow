"""The physical target's registration marker, shared by its admitted controllers."""

import json

from ..contracts import ValidationError

ADMISSION_NAME = "benchflow-target-admission"
AUTHORITY_ANNOTATION = "benchflow.io/admission-authorities"


def authorities(marker: dict) -> dict[str, dict[str, str]]:
    """Read active memberships, including the original single-owner immutable marker."""
    encoded = (marker.get("metadata", {}).get("annotations") or {}).get(
        AUTHORITY_ANNOTATION
    )
    if encoded is None:
        data = marker.get("data") or {}
        role = "local" if data.get("target") == "local" else "remote"
        members = {
            role: {
                key: data.get(key, "") for key in ("target", "control", "control_uid")
            }
        }
    else:
        try:
            members = json.loads(encoded)
        except (ValueError, TypeError) as exc:
            raise ValidationError(
                "Invalid BenchFlow admission authorities on the target registration"
            ) from exc
    if (
        not isinstance(members, dict)
        or not members
        or not members.keys() <= {"local", "remote"}
    ):
        raise ValidationError(
            "Invalid BenchFlow admission authorities on the target registration"
        )
    for role, member in members.items():
        if (
            not isinstance(member, dict)
            or not all(
                isinstance(member.get(key), str) and member[key]
                for key in ("target", "control", "control_uid")
            )
            or (member["target"] == "local") != (role == "local")
        ):
            raise ValidationError(
                "Invalid BenchFlow authority identity on the target registration"
            )
    if len({member["control_uid"] for member in members.values()}) != len(members):
        raise ValidationError(
            "A controller cannot register the same physical target twice"
        )
    return members

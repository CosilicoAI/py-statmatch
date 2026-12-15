"""Print the package version that changelog.yaml implies.

The first entry carries an explicit version; each later entry bumps it by its
``bump`` (major, minor or patch).
"""

import sys

import yaml


def version_from_changelog(path: str) -> str:
    with open(path) as f:
        entries = yaml.safe_load(f)
    major, minor, patch = (int(p) for p in str(entries[0]["version"]).split("."))
    for entry in entries[1:]:
        bump = entry.get("bump")
        if bump == "major":
            major, minor, patch = major + 1, 0, 0
        elif bump == "minor":
            minor, patch = minor + 1, 0
        elif bump == "patch":
            patch += 1
        else:
            raise ValueError(f"Unknown bump {bump!r} in {entry}")
    return f"{major}.{minor}.{patch}"


if __name__ == "__main__":
    print(version_from_changelog(sys.argv[1]))

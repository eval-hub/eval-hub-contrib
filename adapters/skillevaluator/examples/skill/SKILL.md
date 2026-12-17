---
name: changelog-formatter
description: Format a raw list of merged pull requests into a keep-a-changelog release section. Use when the user asks to draft or tidy release notes from a list of PRs or commit messages.
---

# Changelog Formatter

Turns a raw list of PRs, commits or issues into a clean
[keep-a-changelog](https://keepachangelog.com/) section.

## When to use

- The user pastes PRs, commits or issues and asks for release notes.
- The user asks to check a changelog for keep-a-changelog compliance.

## How to use

1. Collect the raw entries (PRs, commits, issues) exactly as given; do not invent items.
2. Group them into: Added, Changed, Fixed, Removed, Security. Skip any empty groups.
3. Rewrite each entry as a single imperative sentence with the PR/issue number.
4. Sort groups alphabetically by group name; within a group, keep the original order.
5. Flag anything that looks like a breaking change with a leading `**BREAKING**`.

## Notes

- Never fabricate version numbers, dates or issue keys that were not in the input.
- If the input is empty, produce an empty section and say so.
- Output one Markdown section headed `## [Unreleased]`.

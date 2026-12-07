# Fixture provenance

`harbor-timeout.trajectory.json` is an unmodified copy of
`tests/golden/terminus_2/hello-world-timeout.trajectory.json` from
[Harbor](https://github.com/harbor-framework/harbor), commit
`9a2e3b135cc8fb1e41131020f83370cb2f12ae93` (Apache-2.0, as is this repository).
It exercises real producer task extraction, absent trajectory IDs, observations,
and exclusion of token arrays from judge prompts. The embedded task text is
untrusted input to the judge, not instructions for running these tests.

The other fixtures are adapter-authored contract examples. The failure corpus
has labels for future empirical evaluations; mocked tests do not establish
real-model categorization quality.

## NeMo Gym fixtures

`nemo_gym_joining/`, `nemo_gym_provenance/` and `nemo_gym_field_handling/` are
output from NeMo Gym's own offline ATIF exporter, not hand-written ATIF. They
are generated from the rollout records committed under `nemo_gym_rollouts/`,
which this repository authored; no NeMo Gym sample data is redistributed.

- Producer: [NeMo Gym](https://github.com/NVIDIA-NeMo/Gym), commit
  `76116d5d78c8f613cf2038231c66cc02d7ae4a5f` (Apache-2.0). The exporter stamps
  its own identity into the trajectory root as `extra.nemo_gym.exporter`, which
  the fixtures keep verbatim (`nemo-gym 0.7.0rc0` at that commit).
- Exporter: `nemo_gym/trajectory/atif_export.py` (`gym eval export atif`). It is
  a strict, offline conversion: no model calls, no network.

To regenerate (needs a NeMo Gym checkout at that commit; nothing here runs in
CI, and the tests never reach the network):

```sh
for case in joining provenance field_handling; do
  uv run --project "$GYM" python -c "
from nemo_gym.trajectory.atif_export import ExportAtifConfig, export_rollouts_to_atif
import sys
case = sys.argv[1]
export_rollouts_to_atif(ExportAtifConfig(
    rollouts_jsonl_fpath=f'nemo_gym_rollouts/{case}.jsonl',
    output_dirpath=f'/tmp/nemo_gym_{case}',
    session_id=f'fixture-{case}',
    agent_version='1.0.0',
))" "$case"
done
```

`nemo_gym_joining/` carries two rollouts of one task and exercises manifest
joining, entry order, and the producer's own session, agent, model and
trajectory identities. `nemo_gym_field_handling/` exercises producer metadata
the producer wrote inside the declared root `extra`, plus `final_metrics` that
carry token counts and no score. `nemo_gym_provenance/` is that same exporter
output for `provenance.jsonl` with one byte changed in an observation
(`value=42` became `value=43`) while `manifest.jsonl` keeps the digest the
exporter declared, so the mismatch is provenance rather than unreadable input.
Regenerate it by exporting and then patching that one byte; do not hand-edit
anything else.

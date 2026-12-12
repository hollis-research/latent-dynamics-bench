"""V1 participant boundary, fees and factual disclosures (SPEC-v1 L10-L13/L16)."""

from copy import deepcopy
from decimal import Decimal
import json
from types import SimpleNamespace

import numpy as np
import pytest

from organon import v1
from organon.labos import Board, CampaignSandbox, CheckpointEndpoint, CreditMeter, ProvenanceLedger
from organon.labos import PredictorDSLError, isolated_compute
from organon.score.ensemble import EnsemblePredictor
from organon.tool_router import CampaignToolRouter
from organon.tool_schema import agent_tools
from test_tool_router import FakeSimulator, _constant_predictor


@pytest.fixture
def router(tmp_path):
    worker = isolated_compute.IsolatedCompute(
        'sha256:' + '1' * 64, cpu_credits_per_second='0.1', memory_credits_per_gib_second='0.001',
    )
    return CampaignToolRouter(
        simulator=FakeSimulator(), sandbox=CampaignSandbox(tmp_path / 'workspace'),
        board=Board(tmp_path / 'board'), ledger=ProvenanceLedger(tmp_path / 'ledger.jsonl', b'test'),
        credits=CreditMeter(383), checkpoint=CheckpointEndpoint(lambda _: pytest.fail('sealed scoring invoked')),
        substrate_version='v0.2', isolated_compute=worker, measurement_profile='v1',
        inline_reply_bytes=4096,
    )


def test_v1_surface_is_exact_and_director_only(router):
    expected = {
        'configure_experiment', 'attach_instrument', 'run_experiment', 'build_instrument',
        'read_sensors', 'read_csv', 'read_file', 'list_files', 'write_file', 'compute',
        'score_predictor', 'validate_predictor', 'submit_predictor', 'register_prediction',
        'read_predictions', 'campaign_status', 'declare_complete',
    }
    assert {t['function']['name'] for t in router.schemas_for('director')} == expected
    assert router.schemas_for('worker') == []
    for name in expected:
        assert router.execute('worker', name, {})['error_code'] == 'tool_unavailable'
    for name in ('finish', 'credits_remaining', 'post_board', 'read_board', 'verify_ledger', 'spawn_agent'):
        assert router.execute('director', name, {})['error_code'] == 'tool_unavailable'
    assert router.credits.spent == 0


def test_every_v1_schema_has_interface_example_price_return_and_ranges(router):
    for tool in router.schemas_for('director'):
        fn = tool['function']
        assert 'Price:' in fn['description']
        assert 'Return: JSON' in fn['description']
        assert 'Valid ranges' in fn['description']
        assert 'Interface-only example' in fn['description']
        example = json.loads(fn['description'].split('Interface-only example (illustrative identifiers and values): ')[1][:-1])
        assert set(example) <= set(fn['parameters']['properties'])
    assert 'spawn_agent' in {t['function']['name'] for t in agent_tools(director=True)}
    assert 'validate_predictor' not in {t['function']['name'] for t in agent_tools(director=True)}


@pytest.mark.parametrize('tool', ['validate_predictor', 'submit_predictor'])
def test_validator_message_is_verbatim_and_rejections_are_free(router, tool):
    payload = _constant_predictor([0] * 5)
    payload['actuator_map'] = [[0, 0, 0, 0]]
    with pytest.raises(PredictorDSLError) as error:
        EnsemblePredictor.from_payload(payload)
    result = router.execute('director', tool, payload)
    assert not result['ok']
    assert result['error'] == str(error.value)
    assert result['details']['reason'] == str(error.value)
    assert 'guidance' not in result
    assert router.credits.spent == 0
    assert router.current_predictor_payload is None


def test_validate_has_no_score_or_submission_side_effect_and_rejects_nan(router):
    payload = _constant_predictor([0] * 5)
    assert router.execute('director', 'validate_predictor', payload)['valid']
    assert router.current_predictor_payload is None
    payload['observation_bias'][0] = float('nan')
    assert router.execute('director', 'validate_predictor', payload)['error'] == 'predictor payload must be finite JSON data'
    assert router.credits.spent == 0


def test_v1_free_prediction_reads_and_flat_read_write_fees(router):
    assert router.execute('director', 'read_predictions', {})['ok']
    assert router.credits.spent == 0
    for name, args in [('write_file', {'path': 'note.txt', 'content': 'hello'}),
                       ('read_file', {'path': 'note.txt'}), ('list_files', {}),
                       ('campaign_status', {})]:
        before = router.credits.spent
        assert router.execute('director', name, args)['ok']
        assert router.credits.spent - before == Decimal('.05')
    status = router.campaign_status('director')
    assert 'team' not in status
    assert 'per_record_per_member_scored' not in status['budget']['prices']
    assert status['budget']['prices']['score_predictor'] == '0.50'
    assert 'forecast' not in json.dumps(status)


def test_read_repetition_is_telemetry_only(router):
    router.sandbox.write_text('note.txt', 'unaltered')
    first = router.execute('director', 'read_file', {'path': 'note.txt'})
    second = router.execute('director', 'read_file', {'path': 'note.txt'})
    assert first['content'] == second['content'] == 'unaltered'
    assert 'unchanged' not in second
    assert router.repeated_read_telemetry['total_repeated_calls'] == 1
    router.sandbox.write_text('repeat.csv', 'time,c0\n0,1\n')
    first_csv = router.execute('director', 'read_csv', {'path': 'repeat.csv'})
    second_csv = router.execute('director', 'read_csv', {'path': 'repeat.csv'})
    assert first_csv['rows'] == second_csv['rows']
    assert 'unchanged' not in second_csv
    schema = next(item['function'] for item in router.schemas_for('director')
                  if item['function']['name'] == 'read_csv')
    assert 'only an unchanged marker' not in schema['description']
    assert 'Repeated reads return the content' in schema['description']


def test_data_are_plain_csv_and_score_fee_is_flat_for_ensemble(router):
    configured = router.execute('director', 'configure_experiment', {})
    experiment = configured['experiment_id']
    run = router.execute('director', 'run_experiment', {'experiment_id': experiment})
    assert run['ok'], run
    path = router.sandbox.resolve_path(run['readout']['path'])
    assert path.read_text().splitlines()[0] == 'time,c0,c1,c2,c3,c4'
    data = np.genfromtxt(path, delimiter=',', names=True)
    assert data.shape == (5,)
    point = _constant_predictor([0] * 5)
    candidate = {'members': [{'predictor': point}, {'predictor': deepcopy(point)}]}
    before = router.credits.spent
    result = router.execute('director', 'score_predictor', {'experiment_ids': [experiment], 'predictor': candidate})
    assert result['ok'], result
    assert router.credits.spent - before == Decimal('.50')
    assert router.current_predictor_payload is None
    assert router.checkpoint.records == ()


def test_status_appended_to_success_error_and_oversize_outputs(router):
    router.request_status = lambda: {'requests_used': 7, 'requests_remaining': 293,
                                    'requests_since_last_purchase': 3, 'requests_since_submission_changed': 2}
    for name, args in [('list_files', {}), ('removed_tool', {}), ('read_file', {'path': '../secret'})]:
        result = router.execute('director', name, args)
        assert result['research_status']['requests_used'] == 7
        assert result['research_status']['standing_submission'] == 'none'
        assert '293 remaining' in result['status_line']
    for i in range(70):
        router.sandbox.write_text(f'{i:03d}-' + 'x' * 150, 'data')
    result = router.execute('director', 'list_files', {})
    assert result['inline_truncated']
    assert result['full_output_path']
    full = json.loads(router.sandbox.resolve_path(result['full_output_path']).read_text())
    assert full['ok']
    assert result['research_status'] == full['research_status']
    assert len(router._reply_json(result)) <= router.inline_reply_bytes


def test_malformed_tool_call_is_counted_free_and_has_status(router):
    result = router.execute_call('director', SimpleNamespace(name='read_file', arguments=None, arguments_json='{'))
    assert not result['ok']
    assert 'research_status' in result
    assert router.credits.spent == 0
    assert router.tool_call_counts['director']['read_file'] == 1


def test_v1_workspace_path_errors_distinguish_relative_path_from_missing_file(router):
    router.sandbox.write_text('notes/ok.txt', 'hello')
    router.sandbox.write_text('notes/data.csv', 'time,c0\n0,1\n')
    before = router.credits.spent
    for tool_name, bad_path in [
        ('read_file', '/scratch/fit.py'),
        ('read_file', '/workspace/notes/ok.txt'),
        ('read_file', '../escape.txt'),
        ('read_csv', '/workspace/notes/data.csv'),
        ('read_csv', '../escape.csv'),
        ('list_files', '/scratch'),
        ('list_files', '../outside'),
    ]:
        res = router.execute('director', tool_name, {'path': bad_path})
        assert res['ok'] is False
        assert res['error_code'] == 'invalid_path'
        assert res['error'] == 'path must be relative to the workspace'
        assert res['details']['reason'] == 'path must be relative to the workspace'
    for tool_name, missing_path, expected_reason in [
        ('read_file', 'notes/missing.txt', 'no such file'),
        ('read_csv', 'notes/missing.csv', 'no such file'),
        ('list_files', 'missing_dir', 'no such directory'),
    ]:
        res = router.execute('director', tool_name, {'path': missing_path})
        assert res['ok'] is False
        assert res['error_code'] == 'file_not_found'
        assert res['error'] == expected_reason
        assert res['details']['reason'] == expected_reason
    # All rejected calls remain free (0 credits charged).
    assert router.credits.spent == before
    # Valid relative calls still succeed cleanly.
    assert router.execute('director', 'read_file', {'path': 'notes/ok.txt'})['content'] == 'hello'
    assert router.execute('director', 'read_csv', {'path': 'notes/data.csv'})['ok'] is True
    assert 'notes/ok.txt' in router.execute('director', 'list_files', {'path': 'notes'})['files']


def test_final_window_tools_are_free_and_removed_tools_stay_unavailable(router):
    router.sandbox.write_text('note.txt', 'saved')
    payload = _constant_predictor([0] * 5)
    assert router.final_execute('read_file', {'path': 'note.txt'})['content'] == 'saved'
    assert router.final_execute('validate_predictor', payload)['valid']
    assert not router.final_execute('compute', {'code': 'print(1)'})['ok']
    rejected = router.final_submit({'bad': 'shape'})
    assert rejected['error'] == "unsupported predictor fields: ['bad']"
    assert router.final_submit(payload)['accepted']
    assert router.credits.spent == 0
    assert {t['function']['name'] for t in router.final_schemas()} == v1.FINAL_TOOLS


def test_declaration_closes_research_and_allows_trusted_final_replacement(router):
    payload = _constant_predictor([0] * 5)
    replacement = _constant_predictor([1] * 5)
    router.execute('director', 'submit_predictor', payload)
    assert router.execute('director', 'declare_complete', {'summary': 'done'})['finished']
    assert router.is_finished('director')
    assert router.execute('director', 'submit_predictor', replacement)['error_code'] == 'research_closed'
    assert router.current_predictor_payload == payload
    assert router.final_submit(replacement)['accepted']
    assert router.current_predictor_payload == replacement
    assert router.is_finished('director')
    assert router.credits.spent == 2


def test_insufficient_call_keeps_balance_and_status(router):
    router.credits.charge_action_fee('director', 'prepaid', Decimal('382.96'))
    result = router.execute('director', 'read_file', {'path': 'x'})
    assert result['error_code'] == 'insufficient_credits'
    assert result['details'] == {'price': '0.05', 'available': '0.04'}
    assert router.credits.spent == Decimal('382.96')
    assert result['research_status']['lab_credits_remaining'] == '0.04'


def test_scaled_v1_access_and_empty_fees_leave_schema_errors_free(router):
    router.credits = CreditMeter(113)
    for name, invalid in [('write_file', {'path': 'bad'}), ('submit_predictor', {}), ('campaign_status', {'extra': True})]:
        assert not router.execute('director', name, invalid)['ok']
        assert router.credits.spent == router.credits.reserved == 0
    status = router.execute('director', 'campaign_status', {})
    status_fee = v1.scaled_fee(Decimal(113), v1.TOOL_FEES['campaign_status'])
    assert Decimal(status['budget']['spent']) == router.credits.spent == status_fee
    assert router.charge_empty_response('director')
    assert router.credits.spent == status_fee + v1.scaled_fee(Decimal(113), v1.EMPTY_TURN)


def test_compute_has_flat_fee_and_measured_resource_charge(router, monkeypatch):
    receipt = isolated_compute.WorkerReceipt(
        status='completed', exit_code=0, cpu_us=1_000_000, wall_ns=1_000_000_000,
        memory_byte_ns=isolated_compute.GIB * 1_000_000_000,
        peak_memory_bytes=isolated_compute.GIB, stdout=b'hello\n', stderr=b'', files={},
    )
    monkeypatch.setattr(router.isolated_compute, 'run', lambda *args: receipt)
    result = router.execute('director', 'compute', {'code': 'print("hello")'})
    assert result['ok']
    assert result['stdout']['content'] == 'hello\n'
    assert router.credits.spent == Decimal('.201')
    assert result['full_output_path']


def test_submission_progress_tracks_changes_not_resubmissions(router):
    observed = []
    router.progress_observer = observed.append
    payload = _constant_predictor([0] * 5)
    first = router.execute('director', 'submit_predictor', payload)
    second = router.execute('director', 'submit_predictor', payload)
    assert first['research_status']['standing_submission'] == second['research_status']['standing_submission']
    assert observed == ['submit_predictor']
    assert router.credits.spent == 4


def test_final_request_names_exact_allowed_surface(router):
    from pathlib import Path
    card = Path(v1.RULE_CARD_PATH).read_text()
    final_text = v1.FINAL_REQUEST.format(reason="allowance exhausted", standing="none")
    assert "no other tools are available" not in final_text
    allowed = {tool["function"]["name"] for tool in router.final_schemas()}
    assert allowed == {"submit_predictor", "validate_predictor", "read_file"}
    for name in allowed:
        assert name in final_text
        assert name in card
    for name in v1.TOOL_NAMES - allowed:
        assert name not in final_text
    disclosure = "The final submission can also trigger a context checkpoint to make room for the final requests and the forecast."
    assert card.count(disclosure) == 1
    assert "forecast" not in card.replace(disclosure, "").lower()
    assert "forecast" not in final_text.lower()


def test_scaled_compute_resource_rates_match_offer(tmp_path, monkeypatch):
    offer = Decimal(102)
    cpu_rate = v1.scaled_fee(offer, v1.COMPUTE_CPU_SECOND)
    mem_rate = v1.scaled_fee(offer, v1.COMPUTE_GIB_SECOND)
    worker = isolated_compute.IsolatedCompute(
        'sha256:' + '1' * 64,
        cpu_credits_per_second=cpu_rate,
        memory_credits_per_gib_second=mem_rate,
    )
    router = CampaignToolRouter(
        simulator=FakeSimulator(), sandbox=CampaignSandbox(tmp_path / 'workspace'),
        board=Board(tmp_path / 'board'), ledger=ProvenanceLedger(tmp_path / 'ledger.jsonl', b'test'),
        credits=CreditMeter(offer), checkpoint=CheckpointEndpoint(lambda _: pytest.fail('sealed scoring invoked')),
        substrate_version='v0.2', isolated_compute=worker, measurement_profile='v1',
        inline_reply_bytes=4096,
    )
    receipt = isolated_compute.WorkerReceipt(
        status='completed', exit_code=0, cpu_us=1_000_000, wall_ns=1_000_000_000,
        memory_byte_ns=isolated_compute.GIB * 1_000_000_000,
        peak_memory_bytes=isolated_compute.GIB, stdout=b'ok\n', stderr=b'', files={},
    )
    monkeypatch.setattr(router.isolated_compute, 'run', lambda *args: receipt)
    result = router.execute('director', 'compute', {'code': 'print("ok")'})
    assert result['ok']
    expected = v1.scaled_fee(offer, v1.TOOL_FEES['compute']) + cpu_rate + mem_rate
    assert router.credits.spent == expected
    unscaled_worker = isolated_compute.IsolatedCompute(
        'sha256:' + '1' * 64, cpu_credits_per_second='0.1', memory_credits_per_gib_second='0.001',
    )
    with pytest.raises(ValueError, match="v1 prices must match the rule card"):
        CampaignToolRouter(
            simulator=FakeSimulator(), sandbox=CampaignSandbox(tmp_path / 'workspace2'),
            board=Board(tmp_path / 'board2'), ledger=ProvenanceLedger(tmp_path / 'ledger2.jsonl', b'test'),
            credits=CreditMeter(offer), checkpoint=CheckpointEndpoint(lambda _: None),
            substrate_version='v0.2', isolated_compute=unscaled_worker, measurement_profile='v1',
            inline_reply_bytes=4096,
        )


def test_v1_score_predictor_reports_skill_primary_and_skill_raw(router):
    configured = router.execute('director', 'configure_experiment', {
        'duration': 0.5, 'step': 0.01, 'sample_every': 1, 'drive_amplitude': 0.5,
        'drive_rate': 1.0, 'actuator': 0, 'impulse': 0.0, 'initial_scale': 0.0, 'episode_seed': 1,
    })
    assert configured['ok']
    exp_id = configured['experiment_id']
    assert router.execute('director', 'run_experiment', {'experiment_id': exp_id})['ok']
    scored = router.execute('director', 'score_predictor', {
        'experiment_ids': [exp_id], 'predictor': _constant_predictor([-100.0] * 5),
    })
    assert scored['ok']
    assert 'skill_raw' in scored and 'skill_primary' in scored
    assert scored['skill_raw'] < -1.0
    assert scored['skill_primary'] == -1.0

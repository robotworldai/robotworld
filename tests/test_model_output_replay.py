import importlib.util
import json
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('paired_replay', Path(__file__).parents[1]/'scripts/validate_harbor_model_replay.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture_trial(tmp_path, success=False):
    runs=tmp_path/'artifacts/simulation';runs.mkdir(parents=True)
    (tmp_path/'result.json').write_text(json.dumps({'agent_info':{'name':'codex'},'exception_info':None}))
    (runs/'episode.json').write_text(json.dumps({'terminal':True,'success':success,'control_step':4}))
    (runs/'service-config.json').write_text(json.dumps({'benchmark':'test','task':'one'}))
    events=[{'event':'execution_requested','data':{'request_id':'x','commands':[{'tool':'apply_action','arguments':{'action':[0.2],'steps':4}}]}},
            {'event':'execution_completed','data':{'request_id':'x','error':None,'execution_uncertain':False}}]
    (runs/'events.jsonl').write_text('\n'.join(json.dumps(e) for e in events))
    return events,runs


@pytest.mark.parametrize('success',[True,False])
def test_extract_uses_this_model_episode_outcome(tmp_path,success):
    fixture_trial(tmp_path,success)
    ref,episode=module.extract(tmp_path,{'benchmark':'test','task':'one'})
    assert ref['expected']=={'success':success,'control_steps':4}
    assert ref['commands']==[{'tool':'apply_action','arguments':{'action':[0.2],'steps':4}}]


def test_uncertain_execution_is_not_a_failure_reference(tmp_path):
    events,runs=fixture_trial(tmp_path)
    events[-1]['data']['execution_uncertain']=True
    (runs/'events.jsonl').write_text('\n'.join(json.dumps(e) for e in events))
    with pytest.raises(ValueError,match='Uncertain'):module.extract(tmp_path,{'benchmark':'test','task':'one'})


def test_replay_cannot_be_used_as_model_source(tmp_path):
    fixture_trial(tmp_path)
    (tmp_path/'result.json').write_text(json.dumps({'agent_info':{'name':'robotworld-reference-replay'}}))
    with pytest.raises(ValueError,match='Source must be a model'):module.extract(tmp_path,{'benchmark':'test','task':'one'})


def test_chunk_boundaries_preserved(tmp_path):
    events,runs=fixture_trial(tmp_path)
    events[0]['data']['commands'].append({'tool':'apply_action','arguments':{'action':[-0.2],'steps':1}})
    (runs/'events.jsonl').write_text('\n'.join(json.dumps(e) for e in events))
    ref,_=module.extract(tmp_path,{'benchmark':'test','task':'one'})
    assert ref['command_batches']==[events[0]['data']['commands']]
    assert len(ref['command_batches'])==1


@pytest.fixture
def paired_run(tmp_path, monkeypatch):
    task = tmp_path / 'one'
    (task / 'tests').mkdir(parents=True)
    (task / 'tests/task.json').write_text(json.dumps({'benchmark': 'test', 'task': 'one'}))
    config = tmp_path / 'model.yaml'
    out = tmp_path / 'output'
    calls = []

    def harbor(args, *, env, **kwargs):
        name = args[args.index('--job-name') + 1]
        calls.append(name)
        job = out / 'jobs' / name
        trial = job / 'one__trial'
        if name == 'one--model':
            fixture_trial(trial)
        else:
            (reference,) = module.read(env['WORLD_REPLAY_REFERENCES'])
            expected = reference['expected']
            runs = trial / 'artifacts/simulation'
            runs.mkdir(parents=True)
            (runs / 'episode.json').write_text(
                json.dumps({'success': expected['success'], 'control_step': expected['control_steps']})
            )
            (trial / 'result.json').write_text(
                json.dumps({'verifier_result': {'rewards': {'reward': int(expected['success'])}}})
            )
            summary = trial / 'agent/robotworld/summary.json'
            summary.parent.mkdir(parents=True)
            summary.write_text('{"errors": []}')
        (job / 'result.json').write_text('{"finished_at": "done"}')

    def run(source=None, model='test/model'):
        config.write_text(
            json.dumps({'tasks': [{'path': str(task)}], 'agents': [{'name': 'codex', 'model_name': model}]})
        )
        argv = ['validate', '--model-config', str(config), '--output', str(out), '--task', 'one']
        if source:
            argv.extend(['--source-trial', str(source)])
        monkeypatch.setattr('sys.argv', argv)
        module.main()
        return module.read(out / 'pairs.json')[0]

    monkeypatch.setattr(module.subprocess, 'run', harbor)
    return run, calls, out


@pytest.mark.parametrize('change', ['actions', 'source', 'cap', 'task'])
def test_replay_must_match_the_source_inputs(tmp_path, paired_run, change):
    run, calls, out = paired_run
    source = tmp_path / 'first' / 'trial'
    events, runs = fixture_trial(source)
    assert run(source)['status'] == 'match'
    actions = out / 'one--actions.json'
    original = actions.read_bytes()

    # Keep the same task, trial name, step count and outcome.
    if change == 'actions':
        events[0]['data']['commands'][0]['arguments']['action'] = [-0.2]
        (runs / 'events.jsonl').write_text('\n'.join(json.dumps(e) for e in events))
    elif change == 'source':
        source = tmp_path / 'second' / 'trial'
        fixture_trial(source)
    elif change == 'cap':
        episode = module.read(runs / 'episode.json')
        (runs / 'episode.json').write_text(json.dumps(dict(episode, control_step_limit=4)))
    else:
        (tmp_path / 'one/instruction.md').write_text('Changed task')
    row = run(source)
    assert row['status'] == 'blocked_or_invalid'
    assert '--output' in row['error']
    assert actions.read_bytes() == original
    assert calls == ['one--replay']


def test_resume_only_reuses_the_same_model_and_replay(paired_run):
    run, calls, out = paired_run
    assert run()['status'] == 'match'
    settings = out / 'one--model.yaml'
    original = settings.read_bytes()
    assert run()['status'] == 'match'
    assert run(model='test/another')['status'] == 'blocked_or_invalid'
    assert settings.read_bytes() == original
    assert calls == ['one--model', 'one--replay']


def test_unidentified_existing_job_is_not_resumed(tmp_path, paired_run):
    run, calls, out = paired_run
    source = tmp_path / 'source'
    fixture_trial(source)
    (out / 'jobs/one--replay').mkdir(parents=True)
    row = run(source)
    assert row['status'] == 'blocked_or_invalid'
    assert '--output' in row['error']
    assert not calls

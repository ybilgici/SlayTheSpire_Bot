import pytest
import yaml

from evaluate import ROOT
from stsbot.experiments.real_training import run_phase


def test_real_evaluation_uses_explicit_game_seed():
    from evaluate import run_episodes
    combats=[]
    rows=run_episodes('random',2,0,[12345],combat_records=combats,environment='real')
    assert rows[0]['invalid_actions']==0
    assert combats and all(r['game_seed']==12345 for r in combats)
    with pytest.raises(ValueError,match='Mock diagnostics'):
        run_episodes('mock_hint',1,0,[1],environment='real')


def test_real_ppo_budget_and_reload(tmp_path):
    config=yaml.safe_load((ROOT/'configs/ppo.yaml').read_text())
    config.update(n_steps=32,batch_size=32,n_epochs=1)
    _,result=run_phase('ppo',1,64,tmp_path/'pilot',config=config)
    assert result['actual_steps']==64
    assert result['reload_matches']
    assert result['training_seconds']>0


def test_real_dqn_requires_explicit_episode_schedule(tmp_path):
    with pytest.raises(ValueError,match='explicit phase1_episodes'):
        run_phase('dqn',1,64,tmp_path/'missing_schedule')


def test_real_dqn_checkpoint_safe_reload(tmp_path):
    config=yaml.safe_load((ROOT/'configs/dqn.yaml').read_text())
    config.update(phase1_episodes=1000,learning_starts=8,batch_size=8)
    _,result=run_phase('dqn',1,32,tmp_path/'dqn',config=config)
    assert result['actual_steps']==32
    assert result['reload_matches']

def test_runner_runs_all_mvp_experiments(runner):
    for name in runner.list_experiments():
        result = runner.run(name)
        assert result.name == name
        assert result.duration_seconds >= 0

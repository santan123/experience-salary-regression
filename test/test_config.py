from salary_experience_regression.utils.config import load_config

def test_config_return_dict(tmp_path):
    config_file = tmp_path/"config.yaml"
    config_file.write_text("""
    data:
        path: data/
        target: salary    
                                
    model:
        type: Linear_Regression                             
    """)
    config = load_config(config_file)

    assert isinstance(config,dict)
    assert config["data"]["target"] == "salary"
    assert config["model"]["type"] == "Linear_Regression"

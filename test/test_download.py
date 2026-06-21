from salary_experience_regression.data.download import download_and_save_data
import os

def test_download():
    target_dir="data/raw"
    path = download_and_save_data("saquib7hussain/experience-salary-dataset",target_dir)
    assert str(path) == str(target_dir)
    assert os.path.exists(path)
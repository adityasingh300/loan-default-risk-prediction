from streamlit.testing.v1 import AppTest
from src.config import ROOT, REPORT


def app():
    return AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=40).run()


def test_pages_and_predictor():
    a = app()
    assert not a.exception
    pages = a.sidebar.radio[0].options
    assert len(pages) == 8
    for name in pages:
        a.sidebar.radio[0].set_value(name).run()
        assert not a.exception, (name, list(a.exception))
        if name == "Loan risk predictor":
            next(x for x in a.button if x.label == "Predict default risk").click().run()
            assert not a.exception and any(
                x.label == "Estimated default" for x in a.metric
            )
        if name == "Model performance":
            for panel in ["Test curves", "Review thresholds"]:
                next(x for x in a.radio if x.label == "Evaluation view").set_value(
                    panel
                ).run()
                assert not a.exception


def test_overview_filters(cohort):
    a = app()
    year = cohort.issue_d.str[:4].max()
    a.multiselect[0].set_value([year]).run()
    expected = cohort[cohort.issue_d.str.startswith(year)]
    assert a.metric[0].value == f"{len(expected):,}"
    assert a.metric[2].value == f"{expected.loan_default.mean():.1%}"


def test_report_artifacts():
    from pptx import Presentation
    import nbformat

    assert len(Presentation(REPORT / "Loan_Default_Risk_Prediction.pptx").slides) == 20
    assert len(list((REPORT / "figures").glob("*.png"))) >= 30
    assert "data:image/png;base64" in (REPORT / "final_report.html").read_text(
        encoding="utf-8"
    )
    books = list((ROOT / "notebooks").glob("*.ipynb"))
    assert len(books) == 7
    for path in books:
        book = nbformat.read(path, as_version=4)
        nbformat.validate(book)
        for cell in book.cells:
            if cell.cell_type == "code":
                assert cell.execution_count is not None
                assert all(o.output_type != "error" for o in cell.outputs)

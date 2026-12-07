import pytest

from app.worker.prompts import PromptStore


def test_template_renders_all_placeholders_and_versions_content(tmp_path):
    path = tmp_path / "short.txt"
    path.write_text("Subject: {{subject}}\nTopic: {{topic}}\nQuestion: {{question}}\n")
    store = PromptStore()

    template = store.load(str(path))
    rendered = template.render(question="What is ARP?", subject="Networks", topic="1.2 LAN")

    assert "What is ARP?" in rendered
    assert "Networks" in rendered
    assert "1.2 LAN" in rendered
    assert len(template.version) == 12
    # Same file is cached with the same version.
    assert store.load(str(path)).version == template.version


def test_braces_in_master_prompt_are_left_alone(tmp_path):
    path = tmp_path / "long.txt"
    path.write_text("Use {curly} braces freely.\nQuestion: {{question}}\n")
    template = PromptStore().load(str(path))

    assert template.render(question="Q", subject="S", topic="T") == (
        "Use {curly} braces freely.\nQuestion: Q\n"
    )


def test_prompt_must_include_question_placeholder(tmp_path):
    path = tmp_path / "bad.txt"
    path.write_text("No placeholder here")

    with pytest.raises(ValueError, match="must contain"):
        PromptStore().load(str(path))

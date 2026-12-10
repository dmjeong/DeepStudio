"""Expose the Qt rule-based augmentation workflow to the native desktop."""
from pathlib import Path
import os

from core.project import ProjectManager
from gen.defect_generator import DEFECT_INFO
from gen.defect_workflow import candidate_ids, candidates, settings_for, validate_settings


def _same_project(job, project):
    path = job.get("project_path")
    return path and os.path.normcase(str(Path(path).resolve())) == os.path.normcase(
        str(Path(ProjectManager.get_active_filepath(project)).resolve()))


def rule_generation_job(bridge, project, job_id):
    job = bridge.manager.read(job_id)["job"]
    if job["kind"] != "defects" or not _same_project(job, project):
        raise ValueError("선택한 증강 기록은 이 프로젝트에 속하지 않습니다.")
    return bridge.manager.directory(job_id)


def rule_generation(bridge, data):
    action = data.get("action")
    project = bridge._load_project(data.get("project_path"), data.get("project_digest") if action == "save" else None)
    if action == "state":
        jobs = bridge.manager.list(project_path=ProjectManager.get_active_filepath(project), limit=1000)
        return {"settings": settings_for(project), "project_digest": project._saved_digest,
                "types": [{"id": value.value, **info} for value, info in DEFECT_INFO.items()],
                "jobs": [{key: row[key] for key in ("id", "created_at", "status")} for row in jobs if row["kind"] == "defects"]}
    if action == "save":
        if data.get("project_digest") is None:
            raise ValueError("열어 둔 프로젝트 버전이 필요합니다.")
        project.defect_generation = validate_settings(data["settings"])
        ProjectManager.save(project)
        return {"project_digest": project._saved_digest}
    if action == "candidates":
        offset = data.get("offset", 0)
        if type(offset) is not int or offset < 0:
            raise ValueError("증강 후보 읽기 위치가 올바르지 않습니다.")
        directory = rule_generation_job(bridge, project, data["job_id"])
        return {"count": len(candidate_ids(directory)), "items": candidates(directory, offset=offset, limit=48)}
    raise ValueError("규칙 증강 작업 종류가 올바르지 않습니다.")

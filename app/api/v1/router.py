from fastapi import APIRouter, Depends
from app.api.dependencies import require_owned_workspaces

from app.api.v1.routes.auth import router as auth_router
from app.api.v1.routes.code_review import router as code_review_router
from app.api.v1.routes.local_context import router as local_context_router
from app.api.v1.routes.code_patch import router as code_patch_router
from app.api.v1.routes.workspace import router as workspace_router
from app.api.v1.routes.execution import router as test_execution_router
from app.api.v1.routes.task_planning import router as task_planning_router
from app.api.v1.routes.agent_orchestration import router as agent_orchestration_router
from app.api.v1.routes.ai_usage import router as ai_usage_router
from app.api.v1.routes.projects import router as projects_router
from app.api.v1.routes.ai_configuration import router as ai_configuration_router
from app.api.v1.routes.project_snapshots import router as project_snapshots_router
from app.api.v1.routes.project_reviews import router as project_reviews_router
from app.api.v1.routes.project_review_tasks import router as project_review_tasks_router
from app.api.v1.routes.project_code_search import router as project_code_search_router
from app.api.v1.routes.project_investigations import router as project_investigations_router
from app.api.v1.routes.project_semantic_index import router as project_semantic_index_router
from app.api.v1.routes.project_references import router as project_references_router
from app.api.v1.routes.project_context_investigation import router as project_context_investigation_router
from app.api.v1.routes.project_conversations import router as project_conversations_router
from app.api.v1.routes.project_workflows import router as project_workflows_router
from app.api.v1.routes.project_execution import router as project_execution_router
from app.api.v1.routes.project_test_jobs import router as project_test_jobs_router


router = APIRouter(prefix="/api/v1")

router.include_router(auth_router)
for legacy_router in (
    code_review_router, local_context_router, code_patch_router, workspace_router,
    test_execution_router, task_planning_router, agent_orchestration_router,
):
    router.include_router(legacy_router, dependencies=[Depends(require_owned_workspaces)])
router.include_router(ai_usage_router)
router.include_router(projects_router)
router.include_router(ai_configuration_router)
router.include_router(project_snapshots_router)
router.include_router(project_reviews_router)
router.include_router(project_review_tasks_router)
router.include_router(project_code_search_router)
router.include_router(project_investigations_router)
router.include_router(project_semantic_index_router)
router.include_router(project_references_router)
router.include_router(project_context_investigation_router)
router.include_router(project_conversations_router)
router.include_router(project_workflows_router)
router.include_router(project_execution_router)
router.include_router(project_test_jobs_router)

"""API user management routes."""

from fastapi import APIRouter, HTTPException, Request

router = APIRouter()


def db_delete_user(user_id: int) -> None:
    pass


@router.get("/users/{user_id}")
async def get_user_profile(user_id: int):
    return {"user_id": user_id, "status": "active"}


@router.delete("/users/{user_id}")
async def delete_user(user_id: int, request: Request):
    # Missing authorization check: anyone can delete any user account
    db_delete_user(user_id)
    return {"status": "deleted", "user_id": user_id}

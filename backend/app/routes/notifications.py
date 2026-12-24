from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.routes.auth import get_required_current_user
from app.services.db import (
    count_unread_notifications,
    delete_notification,
    list_notifications_for_user,
    mark_all_notifications_read,
    mark_notification_read,
)

router = APIRouter(prefix="/api/notifications", tags=["Notifications"])


@router.get("")
def get_notifications(
    limit: int = Query(default=50, ge=1, le=100),
    current_user: dict = Depends(get_required_current_user),
) -> list[dict]:
    return list_notifications_for_user(current_user["id"], limit=limit)


@router.get("/unread-count")
def get_unread_count(
    current_user: dict = Depends(get_required_current_user),
) -> dict:
    return {"unread_count": count_unread_notifications(current_user["id"])}


@router.patch("/{notification_id}/read")
def read_notification(
    notification_id: int,
    current_user: dict = Depends(get_required_current_user),
) -> dict:
    updated = mark_notification_read(notification_id, current_user["id"])
    if not updated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Notification not found.",
        )
    return updated


@router.patch("/read-all")
def read_all_notifications(
    current_user: dict = Depends(get_required_current_user),
) -> dict:
    count = mark_all_notifications_read(current_user["id"])
    return {"marked_read": count, "unread_count": 0}


@router.delete("/{notification_id}")
def remove_notification(
    notification_id: int,
    current_user: dict = Depends(get_required_current_user),
) -> dict:
    deleted = delete_notification(notification_id, current_user["id"])
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Notification not found.",
        )
    return {"deleted": True, "id": notification_id}

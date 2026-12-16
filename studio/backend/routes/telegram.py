# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Telegram channel settings: the bot token, pairing approvals and paired users. Owner only."""

from __future__ import annotations

import asyncio
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from auth import policy
from auth.authentication import get_current_subject
from core import telegram_channel as channel


async def _owner(current_subject: str = Depends(get_current_subject)) -> None:
    await policy.require_owner()


router = APIRouter(dependencies = [Depends(_owner)])


class TelegramUpdate(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    token: Optional[str] = Field(None, max_length = 256)
    enabled: Optional[bool] = None
    allow_tools: Optional[bool] = None
    timezone: Optional[str] = Field(None, max_length = 64)


class PairingDecision(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    approve: bool


def _channel(request: Request) -> channel.TelegramChannel:
    bot = getattr(request.app.state, "telegram_channel", None)
    if bot is None:
        bot = request.app.state.telegram_channel = channel.TelegramChannel(request.app)
    return bot


@router.get("")
async def get_telegram(request: Request) -> dict:
    return await asyncio.to_thread(_channel(request).status)


@router.put("")
async def update_telegram(
    body: TelegramUpdate,
    request: Request,
    current_subject: str = Depends(get_current_subject),
) -> dict:
    bot = _channel(request)
    token = body.token.strip() if body.token is not None else None
    if token is not None and not channel.TOKEN_PATTERN.match(token):
        raise HTTPException(status_code = 400, detail = "That is not a bot token from @BotFather.")
    zone = body.timezone
    if zone is not None:
        from core.scheduled_tasks.schedule import resolve_timezone
        try:
            resolve_timezone(zone)
        except ValueError:
            zone = None

    def change(state: dict) -> None:
        if token is not None or body.enabled is not None:
            state["enabled"] = True if body.enabled is None else body.enabled
            state["subject"] = current_subject
        if body.allow_tools is not None:
            state["allowTools"] = body.allow_tools
        if zone:
            state["timezone"] = zone

    if token is not None:
        await asyncio.to_thread(channel.save_token, token)
    await asyncio.to_thread(channel.change_state, change)
    if token is not None or body.enabled is not None:
        await bot.reload()
    return await asyncio.to_thread(bot.status)


@router.delete("/token")
async def delete_telegram_token(request: Request) -> dict:
    bot = _channel(request)

    def disable(state: dict) -> None:
        state.update(enabled = False, users = {}, pending = {})

    await asyncio.to_thread(channel.delete_token)
    await asyncio.to_thread(channel.change_state, disable)
    await bot.reload()
    return await asyncio.to_thread(bot.status)


@router.post("/pairings/{code}")
async def decide_pairing(code: str, body: PairingDecision, request: Request) -> dict:
    bot = _channel(request)
    if not await bot.approve(code, body.approve):
        raise HTTPException(status_code = 404, detail = "Pairing code not found or expired")
    return await asyncio.to_thread(bot.status)


@router.delete("/users/{user_id}")
async def remove_telegram_user(user_id: str, request: Request) -> dict:
    bot = _channel(request)
    removed = await asyncio.to_thread(
        channel.change_state, lambda state: state["users"].pop(user_id, None)
    )
    if removed is None:
        raise HTTPException(status_code = 404, detail = "Telegram user not found")
    return await asyncio.to_thread(bot.status)

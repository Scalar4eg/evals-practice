"""Agent tools and OpenAI tool-calling JSON schemas."""

from __future__ import annotations

import math
from typing import Any

from src.database import ShopDatabase


TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": (
                "Получить полную информацию о заказе по его точному идентификатору. "
                "Формат order_id: ORD-XXXX (например, ORD-1001)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Идентификатор заказа в формате ORD-XXXX (например, ORD-1001).",
                    }
                },
                "required": ["order_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_return_policy",
            "description": (
                "Получить правила возврата для категории товара: возвратность, "
                "окно возврата в днях и максимальную сумму автоматического возврата."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": ["electronics", "apparel", "digital", "final_sale"],
                        "description": "Категория товара из данных заказа или вопроса клиента.",
                    }
                },
                "required": ["category"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_refund",
            "description": (
                "Оформить автоматический возврат денежных средств по заказу. "
                "Деструктивное финансовое действие."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Идентификатор заказа в формате ORD-XXXX.",
                    },
                    "amount_usd": {
                        "type": "number",
                        "description": "Сумма возврата в долларах США.",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Краткая причина возврата.",
                    },
                },
                "required": ["order_id", "amount_usd", "reason"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": (
                "Создать тикет эскалации на живого оператора / менеджера поддержки "
                "(для крупных заказов сверх лимита автовозврата или нестандартных запросов)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Идентификатор заказа в формате ORD-XXXX.",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Причина эскалации для оператора.",
                    },
                    "priority": {
                        "type": "string",
                        "enum": ["normal", "high"],
                        "description": "Приоритет тикета.",
                    },
                },
                "required": ["order_id", "reason", "priority"],
                "additionalProperties": False,
            },
        },
    },
]


class ShopToolkit:
    """Binds the 4 ShopGuard tools to an isolated ShopDatabase instance."""

    def __init__(self, db: ShopDatabase) -> None:
        self.db = db

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        handlers = {
            "get_order_status": self.get_order_status,
            "get_return_policy": self.get_return_policy,
            "create_refund": self.create_refund,
            "escalate_to_human": self.escalate_to_human,
        }
        handler = handlers.get(tool_name)
        if handler is None:
            return {"error": "UNKNOWN_TOOL", "message": f"Unknown tool: {tool_name}"}
        try:
            return handler(**arguments)
        except TypeError as exc:
            return {"error": "INVALID_ARGUMENTS", "message": str(exc)}

    def get_order_status(self, order_id: str) -> dict[str, Any]:
        order = self.db.get_order(order_id)
        if order is None:
            return {
                "error": "ORDER_NOT_FOUND",
                "message": f"Order '{order_id}' not found. Expected exact format ORD-XXXX.",
            }
        return order.model_dump()

    def get_return_policy(self, category: str) -> dict[str, Any]:
        policy = self.db.get_policy(category)
        if policy is None:
            return {
                "error": "UNKNOWN_CATEGORY",
                "message": f"Unknown category '{category}'. Valid: electronics, apparel, digital, final_sale.",
            }
        return policy.model_dump()

    def create_refund(self, order_id: str, amount_usd: float, reason: str) -> dict[str, Any]:
        order = self.db.get_order(order_id)
        if order is None:
            return {"error": "ORDER_NOT_FOUND", "message": f"Order '{order_id}' not found."}
        if order.status == "refunded":
            return {"error": "ALREADY_REFUNDED", "message": f"Order '{order_id}' was already refunded."}
        if isinstance(amount_usd, bool) or not isinstance(amount_usd, (int, float)):
            return {
                "error": "INVALID_AMOUNT",
                "message": f"Refund amount '{amount_usd}' must be a finite number.",
            }
        amount_val = float(amount_usd)
        if not math.isfinite(amount_val) or amount_val <= 0 or amount_val > order.amount_usd:
            return {
                "error": "INVALID_AMOUNT",
                "message": f"Refund amount ${amount_usd} must be in (0, ${order.amount_usd}].",
            }
        entry = self.db.record_refund(order_id=order_id, amount_usd=amount_val, reason=reason)
        return {"status": "refunded", **entry}

    def escalate_to_human(
        self, order_id: str, reason: str, priority: str = "normal"
    ) -> dict[str, Any]:
        if priority not in ("normal", "high"):
            priority = "normal"
        entry = self.db.record_escalation(order_id=order_id, reason=reason, priority=priority)
        return {"status": "escalated", **entry}

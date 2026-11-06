"""Logic nghiệp vụ của cửa hàng giả lập TechViet: sản phẩm, đơn hàng, đổi trả, hủy đơn.

Hàm thuần Python, lỗi nghiệp vụ thì `raise ToolFailure(...)`; `mcp_server.py` chỉ đăng ký lại thành MCP tool.
Data đọc từ `data/products.json`, `data/orders.json` (đổi thư mục bằng CS_DATA_DIR).
Ngày hiện tại cố định (CS_TODAY, mặc định 2026-11-06) để kết quả đánh giá lặp lại được.
Tool ghi (create_return, cancel_order) không sửa file data: trả kết quả như thật nhưng không lưu,
để chạy đánh giá nhiều lần vẫn cùng một trạng thái.
"""
from __future__ import annotations

from datetime import date
from functools import lru_cache
import json
import os
from pathlib import Path
import re

from .config import ASSIGNMENT_DIR
from .rag import normalize, tokenize
from .schemas import ToolFailure

RETURN_DAYS = 7      # đổi trả vì không ưng ý
DEFECT_DAYS = 30     # đổi mới / hoàn tiền khi lỗi nhà sản xuất
REASONS = ('defect', 'change_mind')
# Từ hỏi thường gặp, bỏ khi so khớp từ khóa sản phẩm.
_STOPWORDS = set('co khong nao cho toi minh ban la gi duoi tren gia bao nhieu con hang mua can tim loai mau '
                 'tu van nhung cai chiec va voi re tot nhat'.split())


def today() -> date:
    return date.fromisoformat(os.getenv('CS_TODAY', '2026-11-06'))


@lru_cache(maxsize=1)
def _load() -> tuple[dict[str, dict], dict[str, dict]]:
    data_dir = Path(os.getenv('CS_DATA_DIR') or ASSIGNMENT_DIR / 'data')
    products = json.loads((data_dir / 'products.json').read_text(encoding='utf-8'))
    orders = json.loads((data_dir / 'orders.json').read_text(encoding='utf-8'))
    return {p['product_id']: p for p in products}, {o['order_id']: o for o in orders}


def products() -> dict[str, dict]:
    return _load()[0]


def orders() -> dict[str, dict]:
    return _load()[1]


# ---------------------------------------------------------------- sản phẩm


def search_products(query: str | None = None, category: str | None = None,
                    max_price: int | None = None, in_stock_only: bool = False) -> list[dict]:
    """Tìm theo từ khóa (không phân biệt dấu) trên tên/loại/thông số, lọc loại, giá tối đa, còn hàng."""
    if max_price is not None and max_price <= 0:
        raise ToolFailure('INVALID_ARGUMENT', 'max_price phải > 0')
    words = [w for w in tokenize(query or '') if w not in _STOPWORDS]
    results = []
    for p in products().values():
        if category and normalize(category) not in normalize(p['category']):
            continue
        if max_price is not None and p['price'] > max_price:
            continue
        if in_stock_only and p['stock'] <= 0:
            continue
        tokens = set(tokenize(f"{p['name']} {p['category']} {p['specs']}"))
        score = sum(w in tokens for w in words)
        if words and score == 0:
            continue
        results.append((score, p))
    results.sort(key=lambda item: (-item[0], item[1]['price']))
    return [{**p, 'in_stock': p['stock'] > 0} for _, p in results[:5]]


# ---------------------------------------------------------------- đơn hàng


def _order(order_id: str) -> dict:
    oid = order_id.strip().upper().replace(' ', '')
    if oid.isdigit():
        oid = 'DH' + oid
    if not re.fullmatch(r'DH\d{4}', oid):
        raise ToolFailure('INVALID_ARGUMENT', f'Mã đơn "{order_id}" sai định dạng (đúng: DH + 4 chữ số, vd DH1001)')
    if oid not in orders():
        raise ToolFailure('NOT_FOUND', f'Không tìm thấy đơn {oid}')
    return orders()[oid]


def get_order(order_id: str) -> dict:
    order = dict(_order(order_id))
    order['total'] = sum(i['price'] * i['qty'] for i in order['items'])
    return order


def check_return(order_id: str, reason: str) -> dict:
    """Kiểm tra điều kiện đổi trả / bảo hành. reason: defect (lỗi nhà sản xuất) | change_mind (không ưng ý)."""
    if reason not in REASONS:
        raise ToolFailure('INVALID_ARGUMENT', f'reason phải là một trong {REASONS}')
    order = _order(order_id)
    result = {'order_id': order['order_id'], 'status': order['status'], 'reason': reason}
    if order['status'] != 'delivered':
        return {**result, 'eligible': False, 'option': 'none',
                'explanation': f"Đơn chưa giao thành công (trạng thái {order['status']}), chưa áp dụng đổi trả."}
    days = (today() - date.fromisoformat(order['delivered_date'])).days
    result.update(delivered_date=order['delivered_date'], days_since_delivery=days)
    if reason == 'change_mind':
        if days <= RETURN_DAYS:
            return {**result, 'eligible': True, 'option': 'return',
                    'explanation': f'Nhận hàng {days} ngày, trong hạn {RETURN_DAYS} ngày đổi trả vì không ưng ý '
                                   '(còn nguyên tem hộp, phí vận chuyển 30.000đ khách chịu).'}
        return {**result, 'eligible': False, 'option': 'none',
                'explanation': f'Nhận hàng {days} ngày, quá hạn {RETURN_DAYS} ngày đổi trả vì không ưng ý.'}
    if days <= DEFECT_DAYS:
        return {**result, 'eligible': True, 'option': 'exchange',
                'explanation': f'Nhận hàng {days} ngày, trong hạn {DEFECT_DAYS} ngày đổi mới hoặc hoàn tiền do lỗi nhà sản xuất.'}
    warranty = []
    for item in order['items']:
        months = products()[item['product_id']]['warranty_months']
        delivered = date.fromisoformat(order['delivered_date'])
        end_month = delivered.month - 1 + months
        end = delivered.replace(year=delivered.year + end_month // 12, month=end_month % 12 + 1)
        warranty.append({'product_id': item['product_id'], 'name': item['name'],
                         'warranty_until': end.isoformat(), 'in_warranty': today() <= end})
    result['warranty'] = warranty
    if any(w['in_warranty'] for w in warranty):
        return {**result, 'eligible': True, 'option': 'warranty',
                'explanation': f'Nhận hàng {days} ngày, quá {DEFECT_DAYS} ngày nên không đổi mới; còn hạn bảo hành, '
                               'được sửa chữa miễn phí (7-14 ngày làm việc).'}
    return {**result, 'eligible': False, 'option': 'none',
            'explanation': 'Đã hết hạn bảo hành; chỉ nhận sửa chữa có tính phí.'}


def create_return(order_id: str, reason: str, note: str | None = None) -> dict:
    """Tạo phiếu đổi trả / bảo hành nếu đủ điều kiện (tự kiểm tra như check_return)."""
    check = check_return(order_id, reason)
    if not check['eligible']:
        raise ToolFailure('NOT_ELIGIBLE', check['explanation'])
    kind = {'return': 'trả hàng/đổi sản phẩm', 'exchange': 'đổi mới/hoàn tiền do lỗi', 'warranty': 'bảo hành'}[check['option']]
    return {'ticket_id': f"RT-{check['order_id']}", 'order_id': check['order_id'], 'type': check['option'],
            'note': note, 'next_steps': f'Đã tạo phiếu {kind}. Shipper đến lấy hàng trong 1-3 ngày làm việc.'}


def cancel_order(order_id: str) -> dict:
    order = _order(order_id)
    status = order['status']
    if status == 'processing':
        refund = ('Không phát sinh hoàn tiền (COD).' if order['payment'] == 'COD'
                  else 'Hoàn tiền trong 5-7 ngày làm việc.')
        return {'order_id': order['order_id'], 'status': 'cancelled', 'refund': refund}
    reasons = {
        'shipping': 'Đơn đang giao, không hủy được; khách có thể từ chối nhận hàng khi shipper giao.',
        'delivered': 'Đơn đã giao, không hủy được; áp dụng chính sách đổi trả.',
        'cancelled': 'Đơn đã được hủy trước đó.',
    }
    raise ToolFailure('NOT_ELIGIBLE', reasons.get(status, f'Không hủy được đơn ở trạng thái {status}'))

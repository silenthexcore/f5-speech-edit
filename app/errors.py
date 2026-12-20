# -*- coding: utf-8 -*-
"""公共异常类型。"""


class Cancelled(Exception):
    """用户主动取消任务。流水线与线程统一用它中断，界面上显示为“已取消”而非失败。"""

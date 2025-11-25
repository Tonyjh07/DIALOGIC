#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DIALOGIC - 双AI对话系统
Dual Intelligent Agents Learning On Generative Interactive Conversations
"""

import os
import json
import time
import signal
import sys
from datetime import datetime
from openai import OpenAI

# 全局变量控制程序退出
graceful_exit = False
force_exit = False
response_in_progress = False

def load_config():
    """加载配置文件"""
    try:
        with open('config.json', 'r', encoding='utf-8') as f:
            config = json.load(f)
        
        # 验证必要的配置项
        required_fields = ['api_key', 'base_url', 'model', 'max_turns', 
                          'ai1_name', 'ai2_name', 'ai1_system_prompt', 
                          'ai2_system_prompt', 'history_file', 'auto_save_interval']
        
        for field in required_fields:
            if field not in config:
                print(f"❌ 配置文件缺少必要的字段: {field}")
                sys.exit(1)
        
        # 检查API密钥是否已设置
        if config['api_key'] == "你的DeepSeek API密钥":
            print("❌ 请先在config.json中设置你的DeepSeek API密钥")
            sys.exit(1)
        
        return config
    except FileNotFoundError:
        print("❌ 未找到config.json文件")
        sys.exit(1)
    except json.JSONDecodeError:
        print("❌ config.json文件格式错误")
        sys.exit(1)

def load_history(history_file):
    """加载历史对话记录"""
    if not os.path.exists(history_file):
        return []
    
    try:
        with open(history_file, 'r', encoding='utf-8') as f:
            history = json.load(f)
        return history
    except Exception as e:
        print(f"❌ 加载历史记录失败: {e}")
        return []

def save_history(history, history_file):
    """保存对话历史"""
    try:
        with open(history_file, 'w', encoding='utf-8') as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        print(f"❌ 保存对话历史失败: {e}")
        return False

def signal_handler(sig, frame):
    """处理中断信号"""
    global graceful_exit, force_exit
    
    if force_exit:
        print("\n💥 强制退出程序...")
        sys.exit(0)
    
    # 第一次按下Ctrl+C
    force_exit = True  # 设置force_exit为True，下次按下则强制退出
    
    if response_in_progress:
        graceful_exit = True
        print("\n⏳ 等待当前回复完成后退出...")
        print("   再次按下Ctrl+C强制退出")
    else:
        print("\n👋 退出程序...")
        sys.exit(0)

def init_client(config):
    """初始化OpenAI客户端"""
    try:
        client = OpenAI(
            api_key=config['api_key'],
            base_url=config['base_url']
        )
        return client
    except Exception as e:
        print(f"❌ 初始化客户端失败: {e}")
        sys.exit(1)

def generate_response(client, config, history, current_ai):
    """生成AI回复"""
    global response_in_progress, graceful_exit, force_exit
    
    response_in_progress = True
    
    try:
        # 准备系统提示词
        if current_ai == 'ai1':
            system_prompt = config['ai1_system_prompt']
            ai_name = config['ai1_name']
        else:
            system_prompt = config['ai2_system_prompt']
            ai_name = config['ai2_name']
        
        # 构建messages
        messages = [{'role': 'system', 'content': system_prompt}]
        
        # 添加对话历史
        for msg in history:
            messages.append({
                'role': 'user' if msg['sender'] != ai_name else 'assistant',
                'content': msg['content']
            })
        
        # 流式调用API
        print(f"🗣️  {ai_name}: ", end="", flush=True)
        
        full_response = ""
        try:
            # 即使收到graceful_exit信号，也要继续生成当前回复
            # 只在收到force_exit信号时才中断生成
            for chunk in client.chat.completions.create(
                model=config['model'],
                messages=messages,
                stream=True
            ):
                # 只有在第二次按下Ctrl+C（force_exit为True）时才中断
                if force_exit and not graceful_exit:
                    break
                    
                if chunk.choices[0].delta.content is not None:
                    content = chunk.choices[0].delta.content
                    print(content, end="", flush=True)
                    full_response += content
        except KeyboardInterrupt:
            # 即使捕获到Ctrl+C，也继续处理当前回复完成
            pass
        
        print()  # 换行
        
        # 记录对话
        if full_response:
            timestamp = datetime.now().isoformat()
            history.append({
                'timestamp': timestamp,
                'sender': ai_name,
                'content': full_response
            })
        
        return full_response
    
    except KeyboardInterrupt:
        # 不在这里立即退出，让主循环处理
        pass
    except Exception as e:
        print(f"\n❌ {ai_name}生成回复失败: {e}")
        return ""
    finally:
        response_in_progress = False
        # 回复完成后，如果设置了graceful_exit，就设置force_exit=True
        # 这样主循环会在下一轮检查时退出
        if graceful_exit:
            force_exit = True

def count_messages(history, ai1_name, ai2_name):
    """统计对话消息数量"""
    ai1_count = sum(1 for msg in history if msg['sender'] == ai1_name)
    ai2_count = sum(1 for msg in history if msg['sender'] == ai2_name)
    return ai1_count, ai2_count

def display_statistics(history, ai1_name, ai2_name):
    """显示对话统计信息"""
    ai1_count, ai2_count = count_messages(history, ai1_name, ai2_name)
    total_count = ai1_count + ai2_count
    
    print("\n📊 对话统计:")
    print(f"   {ai1_name}: {ai1_count} 条消息")
    print(f"   {ai2_name}: {ai2_count} 条消息")
    print(f"   总计: {total_count} 条消息")

def main():
    """主函数"""
    global graceful_exit, force_exit
    
    # 设置信号处理
    signal.signal(signal.SIGINT, signal_handler)
    
    print("🎭 DIALOGIC - 双AI对话系统")
    print("======================")
    
    # 加载配置
    config = load_config()
    
    # 初始化客户端
    client = init_client(config)
    
    # 加载历史记录
    history = load_history(config['history_file'])
    
    if history:
        ai1_count, ai2_count = count_messages(history, config['ai1_name'], config['ai2_name'])
        print(f"\n📜 发现历史记录: {len(history)} 条消息")
        print(f"   {config['ai1_name']}: {ai1_count} 条, {config['ai2_name']}: {ai2_count} 条")
        
        load_choice = input("🔄 是否加载历史记录继续对话? (y/n): ").strip().lower()
        if load_choice != 'y':
            history = []
    
    # 选择起始AI
    if not history:
        print(f"\n🎯 选择起始对话角色:")
        print(f"   1. {config['ai1_name']}")
        print(f"   2. {config['ai2_name']}")
        
        try:
            choice = input("请输入选择 (1/2): ").strip()
            if choice == '1':
                current_ai = 'ai1'
            elif choice == '2':
                current_ai = 'ai2'
            else:
                # 如果输入无效，默认选择甲角色
                print(f"⚠️  输入无效，默认选择: {config['ai1_name']}")
                current_ai = 'ai1'
        except (KeyboardInterrupt, EOFError):
            # 如果用户中断或没有输入，默认选择甲角色
            print(f"\n👋 用户中断或无输入，默认选择: {config['ai1_name']}")
            current_ai = 'ai1'
    else:
        # 根据历史记录决定下一个发言的AI
        last_sender = history[-1]['sender']
        if last_sender == config['ai1_name']:
            current_ai = 'ai2'
        else:
            current_ai = 'ai1'
        print(f"\n▶️  下一个发言: {config['ai1_name'] if current_ai == 'ai1' else config['ai2_name']}")
    
    print(f"\n🎉 开始对话 (Ctrl+C 退出)")
    print("======================")
    
    # 显示历史对话（如果加载了）
    if history:
        print("\n📜 历史对话记录:")
        for msg in history:
            print(f"🗣️  {msg['sender']}: {msg['content']}")
    
    turn_count = len(history)
    
    try:
        # 主对话循环
        while turn_count < config['max_turns']:
            # 先生成回复，再检查退出条件
            response = generate_response(client, config, history, current_ai)
            
            # 检查是否需要退出
            if graceful_exit or force_exit:
                break
            
            if not response:
                # 如果生成失败，等待用户确认继续
                try:
                    retry = input("🔄 是否重试? (y/n): ").strip().lower()
                    if retry != 'y':
                        break
                    continue
                except KeyboardInterrupt:
                    print("\n⏳ 等待当前操作完成...")
                    graceful_exit = True
                    break
            
            turn_count += 1
            
            # 自动保存
            if turn_count % config['auto_save_interval'] == 0:
                if save_history(history, config['history_file']):
                    print(f"💾 对话已自动保存 ({turn_count} 轮)")
            
            # 切换AI
            current_ai = 'ai2' if current_ai == 'ai1' else 'ai1'
            
            # 短暂暂停，让对话更自然
            if not graceful_exit and not force_exit:
                time.sleep(0.5)
        
        # 最终保存
        if save_history(history, config['history_file']):
            print(f"💾 对话历史已保存到: {config['history_file']}")
        
        # 显示统计
        display_statistics(history, config['ai1_name'], config['ai2_name'])
        
        print("🎉 对话结束！感谢使用 DIALOGIC 系统")
        
    except KeyboardInterrupt:
        # 这个异常处理应该不会被触发，因为信号处理函数已经处理了
        print("\n👋 用户中断对话")
        # 尝试保存
        if history and save_history(history, config['history_file']):
            print(f"💾 对话历史已保存到: {config['history_file']}")
    except Exception as e:
        print(f"\n❌ 程序发生错误: {e}")
        # 尝试保存
        if history:
            save_history(history, config['history_file'])

if __name__ == "__main__":
    main()
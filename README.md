# tiny-vla-from-scratch

A small project to build a vision-language-action (VLA) model from scratch in Python.

> [!WARNING]
> This project was made for personal use. I do not recommend using it yourself. It comes with no warranty or support.

## Goal

I want to understand how a robot arm moves and how a VLA model controls it.
I build it step by step with the help of an AI assistant, starting from basic kinematics.
In the end, a simulated 2-link arm should follow commands such as "go to the red circle".

## Progress

- [x] Forward kinematics of a 2-link arm
- [x] Inverse kinematics
- [x] PID control
- [x] Behavior cloning
- [x] Vision-language-action model

![2-link arm](images/arm.png)
![2-link arm drawing a circle](images/circle.gif)
![Same scene, different commands](images/vla.png)

## How to run

    pip install numpy matplotlib torch
    python -m robot.kinematics

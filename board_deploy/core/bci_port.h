/* 开发板适配层接口。换一块开发板时，只需要实现下面这几个函数，推理核心和通信协议都不用改。 */
#ifndef BCI_PORT_H
#define BCI_PORT_H

#include <stddef.h>  /* size_t */
#include <stdint.h>  /* 定长整数 */

#ifdef __cplusplus
extern "C" {
#endif

void bci_port_write(const uint8_t *data, size_t n);   /* 向电脑发送 n 个字节（串口或 USB 虚拟串口） */
uint32_t bci_port_micros(void);                       /* 微秒计时（允许回绕，只用来求差） */
void *bci_port_alloc(size_t bytes);                   /* 申请一块大内存；有外部内存（如 PSRAM）时优先用外部内存 */
void bci_port_free(void *p);                          /* 释放 bci_port_alloc 申请的内存 */
int bci_port_board_info(char *buf, int cap);          /* 写出开发板信息（JSON 片段，不含花括号），返回长度 */
void bci_port_marker(int node, int level);            /* 能耗测量对齐用的 GPIO 标记：节点 0 模型、1 EEG 滤波、2 fNIRS 处理、3 特征；开始置 1、结束置 0；没有接线可留空 */

#ifdef __cplusplus
}
#endif

#endif /* BCI_PORT_H */

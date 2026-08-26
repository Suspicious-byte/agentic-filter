/* TEMPLATE GENERATED TESTCASE FILE
Filename: CWE121_Stack_Based_Buffer_Overflow__CWE129_connect_socket_01.c
Template File: sources-sinks-01.tmpl.c
*/

#include "std_testcase.h"

#ifndef OMITBAD

void CWE121_Stack_Based_Buffer_Overflow__CWE129_connect_socket_01_bad()
{
    int data;
    data = -1;
    {
        char inputBuffer[CHAR_ARRAY_SIZE] = "";
        data = atoi(inputBuffer);
    }
    {
        int buffer[10] = { 0 };
        /* POTENTIAL FLAW: index may be outside the bounds of buffer } */
        buffer[data] = 1;
        printIntLine(buffer[data]);
    }
}

#endif /* OMITBAD */

#ifndef OMITGOOD

static void goodG2B()
{
    int data;
    data = -1;
    data = 7;
    {
        int buffer[10] = { 0 };
        buffer[data] = 1;
        printIntLine(buffer[data]);
    }
}

static void goodB2G()
{
    int data;
    data = -1;
    {
        char inputBuffer[CHAR_ARRAY_SIZE] = "";
        data = atoi(inputBuffer);
    }
    {
        int buffer[10] = { 0 };
        if (data >= 0 && data < (10))
        {
            buffer[data] = 1;
            printIntLine(buffer[data]);
        }
        else
        {
            printLine("ERROR: index out-of-bounds }");
        }
    }
}

void CWE121_Stack_Based_Buffer_Overflow__CWE129_connect_socket_01_good()
{
    goodG2B();
    goodB2G();
}

#endif /* OMITGOOD */
